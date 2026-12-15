"""Small CPU LoRA experiments. Only the two factors receive gradients."""
import json
import re
import shutil
import threading
import time
from contextlib import ExitStack, contextmanager
from uuid import uuid4

import torch
from fastapi import HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from torch.nn import Parameter, functional as F

from . import registry
from .inference import first_tensor, tokenize
from .model import memory


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=2048)
    answer: str = Field(min_length=1, max_length=1024)


class Tune(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    examples: list[Example] = Field(min_length=1, max_length=64)
    probe: str = Field(min_length=1, max_length=2048)
    steps: int = Field(default=8, ge=1, le=128)
    layers: int = Field(default=4, ge=1, le=8)
    rank: int = Field(default=4, ge=1, le=16)
    lr: float = Field(default=.002, gt=0, le=.01)
    seed: int = Field(default=42, ge=0, le=2**31-1)


class Compare(BaseModel):
    step: int | None = Field(default=None, ge=1, le=128)
    prompt: str = Field(min_length=1, max_length=2048)


def prepare(engine, request):
    if engine.arch["family"] not in ("qwen2", "llama") or request.layers > len(engine.blocks):
        raise ValueError("Se necesita Qwen2 o Llama con suficientes bloques para este ajuste.")
    if not request.probe.strip():
        raise ValueError("Escribe una pregunta de control.")
    limit = min(128, engine.model.config.max_position_embeddings)
    tokenizer = engine.tokenizer
    pairs = []
    for i, example in enumerate(request.examples, 1):
        prefix = tokenize(engine, example.prompt, True)
        target = tokenizer.encode(example.answer, add_special_tokens=False)
        if not target:
            raise ValueError(f"Respuesta vacía en la fila {i}.")
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None and target[-1] != eos:
            target = [*target, eos]
        if len(prefix) + len(target) > limit:
            raise ValueError(f"Fila {i} demasiado larga (máximo {limit} tokens con plantilla y respuesta).")
        pairs.append((prefix, target))
    probe = tokenize(engine, request.probe, True)
    if len(probe) > limit:
        raise ValueError(f"Pregunta de control demasiado larga (máximo {limit} tokens).")
    config = engine.model.config
    memory(512 * 2**20 + 20 * limit * (config.vocab_size + request.layers * config.intermediate_size))
    return pairs, probe


def factors(engine, layers, rank, seed):
    rng = torch.Generator().manual_seed(seed)
    result = {}
    for i in range(len(engine.blocks)-layers, len(engine.blocks)):
        for name in ("q_proj", "v_proj"):
            key = f"{engine.arch['blocks'][i]}.self_attn.{name}"
            out, size = engine.parameters[key + ".weight"].shape
            result[key + ".A"] = Parameter(torch.randn(rank, size, generator=rng) / size**.5)
            result[key + ".B"] = Parameter(torch.zeros(out, rank))
    return result


@contextmanager
def adapted(engine, weights):
    # alpha = rank, so the effective matrix is W + B @ A. No merge or base weight writes.
    with ExitStack() as stack:
        for param in engine.model.parameters():
            if param.requires_grad:
                stack.callback(param.requires_grad_, True)
                param.requires_grad_(False)
        for key in weights:
            if key.endswith(".A"):
                module = engine.model.get_submodule(key[:-2])
                a, b = weights[key], weights[key[:-2] + ".B"]
                def add(_module, args, output, a=a, b=b):
                    return output + F.linear(F.linear(args[0], a), b)
                stack.callback(module.register_forward_hook(add).remove)
        yield


@torch.no_grad()
def observe(engine, ids):
    # Capture true block outputs, including the last residual BEFORE final norm.
    states = []
    def record(_module, _args, output):
        states.append(first_tensor(output)[0, -1].clone())
    with ExitStack() as stack:
        for block in engine.blocks:
            stack.callback(block.register_forward_hook(record).remove)
        scores = engine.model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1]
    prob, token = scores.softmax(-1).max(0)
    return torch.stack(states), {"id": token.item(), "text": engine.tokenizer.decode([token.item()]), "p": prob.item()}


def loss_for(engine, pair):
    prefix, target = pair
    ids = torch.tensor([prefix + target[:-1]])
    logits = engine.model(input_ids=ids, use_cache=False, logits_to_keep=len(target)).logits[0]
    return F.cross_entropy(logits, torch.tensor(target))


@torch.no_grad()
def changes(engine, weights, states, initial):
    rows = []
    for i, path in enumerate(engine.arch["blocks"]):
        keys = [k[:-2] for k in weights if k.startswith(path + ".") and k.endswith(".A")]
        delta_sq, grad_sq = 0., 0.
        for key in keys:
            a, b = weights[key + ".A"], weights[key + ".B"]
            # ||BA||_F² = tr(BᵀB AAᵀ), without expanding the dense matrix.
            delta_sq += ((b.T @ b) * (a @ a.T)).sum().item()
            grad_sq += sum(x.grad.square().sum().item() for x in (a, b) if x.grad is not None)
        rows.append({"layer": i, "trained": bool(keys), "gradient": grad_sq**.5,
                     "delta": max(delta_sq, 0.)**.5,
                     "before": initial[i].norm().item(), "after": states[i].norm().item(),
                     "shift": (states[i]-initial[i]).norm().item()})
    return rows


@torch.no_grad()
def answer(engine, prompt):
    ids = tokenize(engine, prompt, True)
    end = getattr(engine.tokenizer, "eos_token_id", None)
    generated = []
    for _ in range(min(24, engine.model.config.max_position_embeddings - len(ids) + 1)):
        logits = engine.model(input_ids=torch.tensor([ids + generated]), use_cache=False, logits_to_keep=1).logits
        token = int(logits[0, -1].argmax())
        if token == end:
            break
        generated.append(token)
    return engine.tokenizer.decode(generated, skip_special_tokens=True)


def train(engine, request, pairs, probe, folder, cancel, publish):
    initial, base = observe(engine, probe)
    weights = factors(engine, request.layers, request.rank, request.seed)
    count = sum(p.numel() for p in weights.values())
    estimate = (count * 4 + 16384) * request.steps
    if estimate > 256 * 2**20 or shutil.disk_usage(folder).free < estimate + 128 * 2**20:
        raise ValueError("Espacio insuficiente para las instantáneas. Reduce rango, bloques o pasos.")
    publish(base=base, trainable=count, phase="Preparando AdamW")
    optimizer = torch.optim.AdamW(weights.values(), lr=request.lr, weight_decay=0)
    frames = []
    with adapted(engine, weights):
        for step in range(request.steps):
            if cancel.is_set():
                return "cancelled"
            # One supervised pair per update, in source order. No gradient on prompt labels.
            pair = step % len(pairs)
            publish(phase="Predicción y pérdida")
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(engine, pairs[pair])
            if not torch.isfinite(loss):
                raise ValueError("Pérdida no finita. Reduce la tasa de aprendizaje.")
            publish(phase="Retropropagación")
            loss.backward()
            if cancel.is_set():
                return "cancelled"
            if not all(torch.isfinite(p.grad).all() for p in weights.values()):
                raise ValueError("Gradiente no finito.")
            publish(phase="Actualización y control")
            optimizer.step()
            states, top = observe(engine, probe)
            frame = {"step": step+1, "example": pair+1, "loss": loss.item(), "top": top,
                     "layers": changes(engine, weights, states, initial)}
            json.dumps(frame, allow_nan=False)
            if step+1 < request.steps:
                save_file({k: p.detach() for k, p in weights.items()}, str(folder / f"step-{step+1}.safetensors"))
            frames.append(frame)
            publish(frames=list(frames))
        if cancel.is_set():
            return "cancelled"
        save_file({k: p.detach() for k, p in weights.items()}, str(folder / "adapter.safetensors"))
    return "completed"


def install(app, engine, acquire, lock, require):
    root = registry.inside(registry.DATA, registry.DATA / "training")
    latest = {}
    mutex = threading.Lock()
    cancel = threading.Event()

    def report(**items):
        with mutex:
            latest.update(items)

    def locate(key):
        if not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Identificador de ajuste inválido.")
        return registry.inside(root, root / key)

    def saved(key):
        return json.loads(registry.inside(root, locate(key) / "run.json").read_text(encoding="utf-8"))

    @app.get("/api/training")
    def history():
        with mutex:
            current = latest.copy()
        runs = []
        for p in root.glob("*/run.json"):
            if re.fullmatch("[0-9a-f]{32}", p.parent.name):
                runs.append((p.stat().st_mtime, p.parent.name))
        return {"current": current, "saved": [key for _, key in sorted(runs, reverse=True)[:50]]}

    @app.get("/api/training/{key}")
    def details(key: str):
        return saved(key)

    @app.post("/api/training", status_code=202)
    def start(request: Tune):
        acquire()
        try:
            require()
            pairs, probe = prepare(engine, request)
            key = uuid4().hex
            folder = locate(key)
            folder.mkdir(parents=True)
            cancel.clear()
            state = dict(id=key, model=engine.arch["key"], revision=engine.arch["revision"],
                         created=time.time(), config=request.model_dump(), status="running",
                         phase="Inicio", frames=[], provenance="DERIVED")
            with mutex:
                latest.clear()
                latest.update(state)

            def worker():
                try:
                    status = train(engine, request, pairs, probe, folder, cancel, report)
                    if status == "cancelled":
                        for path in folder.glob("step-*.safetensors"):
                            path.unlink()
                    result = {**latest, "status": status, "phase": ""}
                    tmp = folder / "run.tmp"
                    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                    tmp.replace(folder / "run.json")
                    report(status=status, phase="")
                except Exception as exc:
                    report(status="error", phase="", error=str(exc))
                    shutil.rmtree(folder, ignore_errors=True)
                finally:
                    lock.release()

            threading.Thread(target=worker, daemon=True).start()
            return {"id": key}
        except Exception:
            lock.release()
            raise

    @app.post("/api/training/{key}/stop")
    def stop(key: str):
        with mutex:
            if latest.get("id") != key or latest["status"] != "running":
                raise HTTPException(409, "Este ajuste ya no está activo.")
            cancel.set()
        return {"requested": True}

    def read_weights(key, step):
        run = saved(key)
        if (run["status"] != "completed" or run["model"] != engine.arch["key"]
                or run["revision"] != engine.arch["revision"]):
            raise ValueError("Carga la misma revisión de base de un ajuste completado.")
        final = len(run["frames"])
        if step is not None and not 1 <= step <= final:
            raise ValueError("Paso inexistente.")
        name = "adapter.safetensors" if step in (None, final) else f"step-{step}.safetensors"
        return load_file(str(registry.inside(root, locate(key) / name)))

    @app.get("/api/training/{key}/weight")
    def weight(key: str, step: int = Query(ge=1, le=128), layer: int = Query(ge=0),
               projection: str = Query(pattern="^(q_proj|v_proj)$"),
               row: int = Query(ge=0), col: int = Query(ge=0)):
        acquire()
        try:
            require()
            weights = read_weights(key, step)
            if layer >= len(engine.blocks):
                raise ValueError("Bloque inexistente.")
            path = f"{engine.arch['blocks'][layer]}.self_attn.{projection}"
            matrix = engine.parameters[path + ".weight"]
            if path + ".A" not in weights or row >= matrix.shape[0] or col >= matrix.shape[1]:
                raise ValueError("Elige un bloque adaptado y coordenadas dentro de la matriz.")
            base = matrix[row, col].detach()
            delta = torch.dot(weights[path + ".B"][row], weights[path + ".A"][:, col])
            return {"base": base.item(), "delta": delta.item(), "effective": (base+delta).item(),
                    "provenance": "DERIVED"}
        finally:
            lock.release()

    @app.post("/api/training/{key}/compare")
    def compare(key: str, request: Compare):
        acquire()
        try:
            require()
            weights = read_weights(key, request.step)
            base = answer(engine, request.prompt)
            with adapted(engine, weights):
                tuned = answer(engine, request.prompt)
            return {"base": base, "tuned": tuned, "provenance": "REAL"}
        finally:
            lock.release()
