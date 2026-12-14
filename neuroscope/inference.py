import time
from contextlib import ExitStack

import torch
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
import transformers

from . import trace
from .model import memory
from .tensors import scalar


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=8192)
    max_new: int = Field(default=32, ge=1, le=32)
    profile: Literal["LIGHT", "STANDARD", "RESEARCH"] = "STANDARD"
    layer: int = Field(default=0, ge=0)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    chat: bool = True


def tokenize(engine, prompt, chat):
    tok = engine.tokenizer
    if chat and tok.chat_template:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
    else:
        ids = tok.encode(prompt)
    bound = min(256, getattr(engine.model.config, "max_position_embeddings", 256))
    if not ids or len(ids) > bound:
        raise ValueError(f"Se requieren entre 1 y {bound} tokens, incluida la plantilla.")
    return ids


def prepare(engine, request):
    ids = tokenize(engine, request.prompt, request.chat)
    if request.layer >= len(engine.blocks):
        raise ValueError("La capa no existe.")
    context = engine.model.config.max_position_embeddings
    if len(ids) + request.max_new - 1 > context:
        raise ValueError("La ejecución supera el contexto del modelo.")
    a = engine.arch
    q, d, h = len(ids), a["hidden"], a["heads"]
    intermediate = getattr(engine.model.config, "intermediate_size", None) or 4 * d
    residual = 4 * d * (len(engine.blocks) + 3) * (q + request.max_new)
    attention = 4 * h * (q ** 2 + request.max_new * (q + request.max_new))
    research = 4 * (13 * d + 6 * intermediate) * (q + request.max_new)
    disk = 2 ** 20 + request.max_new * (4 * engine.model.config.vocab_size + 65536)
    if request.profile != "LIGHT":
        disk += residual + attention
    if request.profile == "RESEARCH":
        disk += research
    workspace = 16 * h * q ** 2 + 8 * q * (intermediate + d)
    transient = workspace + disk + 256 * 2**20
    memory(transient)
    return ids, trace.create({
        "request": request.model_dump(), "input_ids": ids,
        "pieces": engine.tokenizer.convert_ids_to_tokens(ids),
        "display_pieces": [engine.tokenizer.decode([token]) for token in ids],
        "model": a["key"], "revision": a["revision"], "family": a["family"],
        "blocks": a["blocks"], "hidden": d, "heads": h, "kv_heads": a["kv_heads"],
        "estimate_bytes": disk, "transient_estimate_bytes": transient,
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                    "dtype": a["dtype"], "threads": torch.get_num_threads(), "attention": "eager"},
        "provenance": "REAL",
    }, disk)


def first_tensor(output):
    return output[0] if isinstance(output, (tuple, list)) else output


class Capture:
    def __init__(self, engine, request, operations=True):
        self.engine, self.request, self.operations = engine, request, operations
        self.reset()

    def reset(self):
        self.arrays, self.events = {}, []

    def record(self, name, tensor, retain, stored_provenance="REAL"):
        data = tensor.detach()
        vector = data[0, -1].float() if data.ndim == 3 else data.float().flatten()
        self.events.append({"name": name, "shape": list(data.shape), "scope": "last_token" if data.ndim == 3 else "full",
                            "l2": scalar(torch.linalg.vector_norm(vector)),
                            "mean": scalar(vector.mean()), "max_abs": scalar(vector.abs().max()),
                            "stored": retain, "stored_provenance": stored_provenance if retain else "UNAVAILABLE",
                            "provenance": "DERIVED"})
        if retain:
            self.arrays[name] = data.detach().cpu().contiguous().numpy().copy()

    def __enter__(self):
        self.stack = ExitStack()
        engine, a = self.engine, self.engine.adapter
        retain = self.request.profile != "LIGHT"
        detail = self.request.profile == "RESEARCH"

        def watch(module, name, save=False, pre=False):
            def after(_module, _args, output):
                self.record(name, first_tensor(output), save)

            def before(_module, args, kwargs):
                self.record(name, args[0] if args else kwargs["hidden_states"], save)

            handle = (module.register_forward_pre_hook(before, with_kwargs=True) if pre
                      else module.register_forward_hook(after))
            self.stack.callback(handle.remove)

        try:
            watch(engine.model.get_submodule(a.embedding), "embedding", retain)
            if detail and self.operations and engine.arch["family"] == "qwen2":
                def rotary(_module, _args, output):
                    self.record("RoPE.cos", output[0], True)
                    self.record("RoPE.sin", output[1], True)
                self.stack.callback(engine.model.get_submodule("model.rotary_emb").register_forward_hook(rotary).remove)
            for index, block in enumerate(engine.blocks):
                prefix = f"L{index}"
                if index == 0:
                    watch(block, "residual_inicial", retain, pre=True)
                selected = self.operations and index == self.request.layer
                if selected:
                    watch(block, f"{prefix}.entrada", detail, pre=True)
                    watch(block.get_submodule(a.attention_norm), f"{prefix}.norm_atención", detail)
                    attn = block.get_submodule(a.attention)
                    for child in ("q_proj", "k_proj", "v_proj", "c_attn"):
                        if hasattr(attn, child):
                            watch(getattr(attn, child), f"{prefix}.{child}", detail)
                    if retain:
                        def keep_attention(_module, _args, output, label=prefix):
                            if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
                                self.record(f"{label}.attention", output[1], True)
                        self.stack.callback(attn.register_forward_hook(keep_attention).remove)
                    watch(attn, f"{prefix}.salida_atención", detail)
                    norm = block.get_submodule(a.mlp_norm)
                    watch(norm, f"{prefix}.residual_atención", detail, pre=True)
                    watch(norm, f"{prefix}.norm_mlp", detail)
                    mlp = block.get_submodule(a.mlp)
                    for child in ("gate_proj", "up_proj", "c_fc", "act_fn", "act"):
                        if isinstance(getattr(mlp, child, None), torch.nn.Module):
                            watch(getattr(mlp, child), f"{prefix}.{child}", detail)
                    watch(mlp.get_submodule(a.mlp_output), f"{prefix}.activación_mlp", detail, pre=True)
                    watch(mlp, f"{prefix}.salida_mlp", detail)
                watch(block, f"{prefix}.residual", retain)
            watch(engine.model.get_submodule(a.final_norm), "norm_final", retain)
            watch(engine.model.get_output_embeddings(), "lm_head", False)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def capture_rotary_and_cache(self, cache, tokens):
        prefix = f"L{self.request.layer}"
        if "RoPE.cos" not in self.arrays or f"{prefix}.q_proj" not in self.arrays:
            return
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        dim = self.engine.arch["head_dim"]
        def as_heads(key):
            data = torch.from_numpy(self.arrays[key])
            return data.view(*data.shape[:-1], -1, dim).transpose(1, 2)

        cos, sin = (torch.from_numpy(self.arrays[f"RoPE.{name}"]) for name in ("cos", "sin"))
        raw_q, raw_k = (as_heads(f"{prefix}.{name}_proj") for name in ("q", "k"))
        q, _ = apply_rotary_pos_emb(raw_q, raw_k, cos, sin)
        layer = cache.layers[self.request.layer]
        self.record(f"{prefix}.q_rotary", q, True, stored_provenance="DERIVED")
        self.record(f"{prefix}.k_cache_new", layer.keys[..., -tokens:, :], True)
        self.record(f"{prefix}.v_cache_new", layer.values[..., -tokens:, :], True)
        position = next(i for i, event in enumerate(self.events) if event["name"] == f"{prefix}.v_proj") + 1
        rotary_events = self.events[-3:]
        del self.events[-3:]
        self.events[position:position] = rotary_events


def logits_step(engine, ids, cache=None, output_attentions=False):
    return engine.model(input_ids=torch.tensor([ids]), past_key_values=cache,
                        use_cache=True, output_attentions=output_attentions, logits_to_keep=1)


def distribution(logits):
    probs = logits.softmax(-1)
    values, ids = logits.topk(min(10, logits.numel()))
    entropy = -(probs * logits.log_softmax(-1)).sum()
    return probs, {"top": [{"id": int(i), "logit": float(v), "p": float(probs[i])} for i, v in zip(ids, values)],
                   "entropy": float(entropy), "margin": float(values[0] - values[1]), "provenance": "DERIVED"}


@torch.inference_mode()
def generate(engine, request, ids, path, stop):
    started = time.perf_counter()
    cache, generated = None, []
    eos = engine.model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    outcome = "completed"
    try:
        with Capture(engine, request) as capture:
            previous = ids
            for step in range(request.max_new):
                if stop.is_set():
                    outcome = "cancelled"
                    break
                memory(1)
                capture.reset()
                before = time.perf_counter()
                output = logits_step(engine, previous, cache)
                if stop.is_set():
                    outcome = "cancelled"
                    break
                cache = output.past_key_values
                capture.capture_rotary_and_cache(cache, len(previous))
                logits = output.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Los logits contienen valores no finitos.")
                next_id = int(logits.argmax())
                _, projected = distribution(logits)
                for item in projected["top"]:
                    item["text"] = engine.tokenizer.decode([item["id"]])
                generated.append(next_id)
                capture.arrays["logits"] = logits.numpy().copy()
                position = len(ids) + step - 1
                frame = {"step": step, "phase": "decode" if step else "prefill", "position": position,
                         "forward_ids": previous, "positions": list(range(position - len(previous) + 1, position + 1)),
                         "kv_tokens": int(cache.get_seq_length()), "token": next_id,
                         "piece": engine.tokenizer.convert_ids_to_tokens(next_id),
                         "display_piece": engine.tokenizer.decode([next_id]),
                         "text": engine.tokenizer.decode(generated, skip_special_tokens=True),
                         "elapsed_ms": (time.perf_counter() - before) * 1000, "events": capture.events,
                         "distribution": projected, "provenance": "REAL"}
                trace.save_step(path, frame, capture.arrays)
                previous = [next_id]
                if next_id in eos:
                    break
    except Exception as exc:
        trace.atomic(path / "done.json", {"status": "error", "error": str(exc), "steps": len(list(path.glob("[0-9]*.json")))})
        return
    trace.atomic(path / "done.json", {"status": outcome, "steps": len(generated),
                                     "elapsed_ms": (time.perf_counter() - started) * 1000,
                                     "text": engine.tokenizer.decode(generated, skip_special_tokens=True)})
