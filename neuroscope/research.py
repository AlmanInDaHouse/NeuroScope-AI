import csv
import io
import json
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import torch
from fastapi import Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import rankdata
from transformers import __version__ as transformers_version

from . import ltdm, trace
from .inference import Capture, Run, distribution, logits_step, tokenize
from .registry import DATA, inside


class Intervention(Run):
    kind: Literal["neuron", "head", "scale", "replace", "patch", "weight"]
    index: int = Field(default=0, ge=0)
    position: int = Field(default=-1, ge=-1, le=255)
    value: float = Field(default=0, ge=-100, le=100, allow_inf_nan=False)
    source: str = Field(default="", max_length=8192)
    source_position: int = Field(default=-1, ge=-1, le=255)
    tensor: str = Field(default="", max_length=250)
    coordinates: list[int] = Field(default_factory=list, max_length=8)


class Alignment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=8192)
    position: int = Field(default=-1, ge=-1, le=255)
    start: int | None = Field(default=None, ge=0, le=255)


class LTDMRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompts: list[Alignment] = Field(min_length=2, max_length=5)
    chat: bool = True


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data: str = Field(min_length=1, max_length=55000)
    format: Literal["csv", "jsonl"]
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    max_new: int = Field(default=8, ge=1, le=32)


class Label(BaseModel):
    index: int = Field(ge=0)
    correct: bool


def ranking(engine, logits, selected=None):
    probs, result = distribution(logits)
    for item in result["top"]:
        item["text"] = engine.tokenizer.decode([item["id"]])
    if selected is not None:
        if not 0 <= selected < len(logits):
            raise ValueError("ID de vocabulario fuera de rango.")
        result["selected"] = {"id": selected, "rank": int((logits > logits[selected]).sum()) + 1,
                              "p": float(probs[selected]), "logit": float(logits[selected])}
    return result


def lens(engine, vector):
    norm = engine.model.get_submodule(engine.adapter.final_norm)
    return engine.model.get_output_embeddings()(norm(vector))


def index_at(index, length):
    if index >= length:
        raise ValueError("Posición fuera del prefijo disponible.")
    return length - 1 if index == -1 else index


@contextmanager
def temporary(engine, request, length, patched):
    a = engine.adapter
    block = engine.blocks[request.layer]
    prior = {}
    if request.kind == "weight":
        if request.tensor not in engine.parameters:
            raise ValueError("Tensor inexistente.")
        weight = engine.parameters[request.tensor]
        at = tuple(request.coordinates)
        if len(at) != weight.ndim or any(not 0 <= i < n for i, n in zip(at, weight.shape)):
            raise ValueError("Coordenadas inválidas.")
        original = weight[at].clone()
        try:
            weight[at] = request.value
            prior.update(before=float(original), after=float(weight[at]))
            yield prior
        finally:
            weight[at] = original
        return
    position = index_at(request.position, length)
    if request.kind == "head":
        if request.index >= engine.arch["heads"]:
            raise ValueError("Cabeza fuera de rango.")
        module = block.get_submodule(f"{a.attention}.{a.attention_output}")
        size = engine.arch["head_dim"]
        section = slice(request.index * size, (request.index + 1) * size)
    else:
        module = block.get_submodule(f"{a.mlp}.{a.mlp_output}") if request.kind != "patch" else block.get_submodule(a.mlp)
        section = slice(None) if request.kind == "patch" else slice(request.index, request.index + 1)

    def replace(data):
        output = data.clone()
        selected = output[0, position, section]
        if selected.numel() == 0:
            raise ValueError("Neurona fuera de rango.")
        prior["before"] = selected.tolist()
        if request.kind == "patch":
            selected.copy_(patched)
        elif request.kind == "scale":
            selected.mul_(request.value)
        else:
            selected.fill_(request.value if request.kind == "replace" else 0)
        prior["after"] = selected.tolist()
        return output

    def pre(_module, args):
        return (replace(args[0]), *args[1:])

    def post(_module, _args, output):
        return replace(output)

    hook = module.register_forward_hook(post) if request.kind == "patch" else module.register_forward_pre_hook(pre)
    try:
        yield prior
    finally:
        hook.remove()


@torch.inference_mode()
def intervene(engine, request):
    ids = tokenize(engine, request.prompt, request.chat)
    if request.layer >= len(engine.blocks):
        raise ValueError("Capa fuera de rango.")
    root = DATA / "interventions"
    trace.check_space(root, engine.model.config.vocab_size * 24 + 2**20, 256 * 2**20)
    baseline = logits_step(engine, ids).logits[0, -1].clone()
    patched = None
    if request.kind == "patch":
        source = tokenize(engine, request.source, request.chat)
        index = index_at(request.source_position, len(source))
        captured = []
        module = engine.blocks[request.layer].get_submodule(engine.adapter.mlp)
        def capture(_m, _a, output):
            captured.append(output[0, index].clone())
        handle = module.register_forward_hook(capture)
        try:
            logits_step(engine, source)
        finally:
            handle.remove()
        patched = captured[0]
    with temporary(engine, request, len(ids), patched) as prior:
        experimental = logits_step(engine, ids).logits[0, -1].clone()
    restored = logits_step(engine, ids).logits[0, -1]
    delta = experimental - baseline
    p, q = baseline.softmax(-1), experimental.softmax(-1)
    candidates = torch.unique(torch.cat((baseline.topk(5).indices, experimental.topk(5).indices,
                                         delta.abs().topk(5).indices)))
    record = {"id": uuid.uuid4().hex, "time": datetime.now(timezone.utc).isoformat(),
              "model": engine.arch["key"], "revision": engine.arch["revision"], "request": request.model_dump(),
              "input_ids": ids, "activation": prior, "baseline": ranking(engine, baseline),
              "experimental": ranking(engine, experimental),
              "delta": [{"id": int(i), "text": engine.tokenizer.decode([int(i)]),
                         "logit": float(delta[i]), "p": float(q[i] - p[i])} for i in candidates],
              "kl_baseline_experimental": max(0., float((p * (baseline.log_softmax(-1) - experimental.log_softmax(-1))).sum())),
              "restoration_max_abs": float((restored - baseline).abs().max()),
              "restored": torch.allclose(restored, baseline, atol=1e-6, rtol=1e-5), "provenance": "DERIVED"}
    trace.save_arrays(root / f"{record['id']}.npz", {
        "baseline_logits": baseline.numpy(), "experimental_logits": experimental.numpy(), "delta_logits": delta.numpy(),
        "baseline_probabilities": p.numpy(), "experimental_probabilities": q.numpy(), "delta_probabilities": (q - p).numpy(),
    }, compress=True)
    trace.atomic(root / f"{record['id']}.json", record)
    return record


@torch.inference_mode()
def trajectories(engine, request):
    paths, reports = [], []
    for alignment in request.prompts:
        ids = tokenize(engine, alignment.prompt, request.chat)
        end = index_at(alignment.position, len(ids))
        start = alignment.start if alignment.start is not None else end
        if start > end:
            raise ValueError("El span debe terminar en la posición seleccionada o después de su inicio.")
        capture_request = Run(prompt=alignment.prompt, profile="STANDARD")
        with Capture(engine, capture_request, operations=False) as capture:
            logits_step(engine, ids[:end + 1])
        names = ["residual_inicial", *(f"L{i}.residual" for i in range(len(engine.blocks)))]
        vectors = np.stack([capture.arrays[name][0, start:end + 1].mean(axis=0, dtype=np.float64) for name in names])
        paths.append(vectors)
        metrics = ltdm.trajectory(vectors)
        for vector, metric in zip(vectors, metrics):
            metric["projection_entropy"] = distribution(lens(engine, torch.from_numpy(vector).float()))[1]["entropy"]
        reports.append({"prompt": alignment.prompt, "metrics": metrics, "span": [start, end],
                        "tokens": engine.tokenizer.convert_ids_to_tokens(ids), "ids": ids})
    coordinates, variance = ltdm.joint_pca(paths)
    return {"series": reports, "coordinates": coordinates, "explained_variance": variance,
            "pairs": ltdm.compare(paths), "provenance": "DERIVED"}


def record_path(kind, identifier, suffix=".json"):
    if not identifier or any(c not in "abcdef0123456789" for c in identifier) or len(identifier) != 32:
        raise ValueError("Identificador de registro inválido.")
    root = DATA / kind
    return inside(root, root / f"{identifier}{suffix}")


def parse_dataset(request):
    if request.format == "csv":
        source = list(csv.DictReader(io.StringIO(request.data)))
    else:
        source = [json.loads(row) for row in request.data.splitlines() if row.strip()]
    if not 1 <= len(source) <= 100:
        raise ValueError("Importa entre 1 y 100 ejemplos.")
    rows = []
    for row in source:
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("Cada fila requiere un prompt no vacío.")
        rows.append({"prompt": row["prompt"], "expected": str(row.get("expected", "")),
                     "group": str(row.get("group", row["prompt"])), "difficulty": str(row.get("difficulty", ""))})
    return rows


@torch.inference_mode()
def experiment_case(engine, case, config):
    ids = tokenize(engine, case["prompt"], True)
    with Capture(engine, Run(prompt=case["prompt"], profile="STANDARD"), operations=False) as capture:
        output = logits_step(engine, ids)
    logits = output.logits[0, -1]
    features = distribution(logits)[1]
    vectors = np.stack([capture.arrays["embedding"][0, -1],
                        *(capture.arrays[f"L{i}.residual"][0, -1] for i in range(len(engine.blocks)))])
    path = ltdm.trajectory(vectors)
    generated = []
    eos = engine.model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    for step in range(config["max_new"]):
        token = int(logits.argmax())
        generated.append(token)
        if token in eos or step + 1 == config["max_new"]:
            break
        output = logits_step(engine, [token], output.past_key_values)
        logits = output.logits[0, -1]
    return {"answer": engine.tokenizer.decode(generated, skip_special_tokens=True), "generated_ids": generated,
            "features": {"entropy": features["entropy"], "margin": features["margin"],
                         "path_length": path[-1]["cumulative_length"], "last_norm": path[-1]["l2"],
                         "prompt_tokens": len(ids)}, "feature_time": "prefill", "correct": None}


def group_report(rows, seed):
    labeled = [r for r in rows if r.get("correct") is not None]
    result = {}
    rng = np.random.default_rng(seed)
    for feature in ("entropy", "margin", "path_length", "last_norm", "prompt_tokens"):
        groups = {}
        for row in labeled:
            key = (row["group"], row["correct"], row["difficulty"])
            groups.setdefault(key, []).append(row["features"][feature])
        strata = {}
        for (group, correct, difficulty), values in groups.items():
            strata.setdefault(difficulty, {}).setdefault(group, {}).update({correct: np.mean(values)})
        reports = {}
        for difficulty, grouped in strata.items():
            exclusive = [(next(iter(scores)), next(iter(scores.values()))) for scores in grouped.values() if len(scores) == 1]
            positive = np.array([value for label, value in exclusive if label])
            negative = np.array([value for label, value in exclusive if not label])
            if len(positive) < 2 or len(negative) < 2:
                continue
            delta = positive.mean() - negative.mean()
            bootstrap = rng.choice(positive, (1000, len(positive))).mean(1) - rng.choice(negative, (1000, len(negative))).mean(1)
            ranks = rankdata(np.r_[positive, negative])
            auc = (ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))
            variance = ((len(positive)-1)*positive.var(ddof=1) + (len(negative)-1)*negative.var(ddof=1)) / (len(positive)+len(negative)-2)
            reports[difficulty or "sin dificultad"] = {"n_correct": len(positive), "n_incorrect": len(negative),
                "mean_delta": float(delta), "bootstrap_ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                "cohen_d": float(delta / np.sqrt(variance)) if variance else None, "roc_auc_descriptive": float(auc)}
        result[feature] = reports
    length_adjusted = {}
    for difficulty in sorted({row["difficulty"] for row in labeled}):
        subset = [row for row in labeled if row["difficulty"] == difficulty]
        for bucket in sorted({row["features"]["prompt_tokens"] // 8 for row in subset}):
            eligible = [row for row in subset if row["features"]["prompt_tokens"] // 8 == bucket]
            grouped = {}
            for row in eligible:
                grouped.setdefault(row["group"], set()).add(row["correct"])
            clean = [row for row in eligible if len(grouped[row["group"]]) == 1]
            estimates = {}
            for feature in ("entropy", "margin", "path_length", "last_norm"):
                means = {}
                for row in clean:
                    means.setdefault(row["group"], []).append(row["features"][feature])
                pos = [np.mean(values) for group, values in means.items() if True in grouped[group]]
                neg = [np.mean(values) for group, values in means.items() if False in grouped[group]]
                if len(pos) >= 2 and len(neg) >= 2:
                    bootstrap = rng.choice(pos, (1000, len(pos))).mean(1) - rng.choice(neg, (1000, len(neg))).mean(1)
                    estimates[feature] = {"n_correct": len(pos), "n_incorrect": len(neg),
                                          "mean_delta": float(np.mean(pos) - np.mean(neg)),
                                          "bootstrap_ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist()}
            if estimates:
                length_adjusted[f"{difficulty or 'sin dificultad'}, {bucket*8}–{bucket*8+7} tokens"] = estimates
    return {"labeled": len(labeled), "results": result, "length_adjusted": length_adjusted,
            "method": "Agregación por grupo, estratos de dificultad y longitud, bootstrap por grupo",
            "provenance": "DERIVED"}


def install(app, engine, acquire, lock, require):
    experiment_io = threading.Lock()

    @app.get("/api/traces/{run_id}/{step}/lens")
    @torch.inference_mode()
    def logit_lens(run_id: str, step: int, position: int = Query(-1, ge=-1), token: int | None = Query(None, ge=0)):
        acquire()
        try:
            require()
            path = trace.location(run_id)
            meta = trace.read(path / "meta.json")
            if meta["model"] != engine.arch["key"] or meta["revision"] != engine.arch["revision"]:
                raise ValueError("Carga la revisión exacta utilizada en la traza.")
            if meta["request"]["profile"] == "LIGHT":
                raise ValueError("El perfil LIGHT no guarda estados residuales.")
            with np.load(path / f"{step}.npz", allow_pickle=False) as arrays:
                final = arrays["logits"]
                frames = []
                initial = "residual_inicial" if "residual_inicial" in arrays.files else "embedding"
                for name in [initial, *(f"L{i}.residual" for i in range(len(engine.blocks)))]:
                    state = arrays[name][0]
                    pos = index_at(position, len(state))
                    frames.append({"name": name, **ranking(engine, lens(engine, torch.from_numpy(state[pos])), token)})
                return {"layers": frames, "final": ranking(engine, torch.from_numpy(final), token),
                        "reference_position": len(state) - 1, "selected_position": pos, "provenance": "DERIVED"}
        finally:
            lock.release()

    @app.post("/api/interventions")
    def intervention(request: Intervention):
        acquire()
        try:
            require()
            return intervene(engine, request)
        finally:
            lock.release()

    @app.get("/api/interventions")
    def all_interventions():
        root = DATA / "interventions"
        files = sorted(root.glob("*.json"), key=lambda file: file.stat().st_mtime, reverse=True)[:100]
        result = []
        for file in files:
            item = trace.read(file)
            result.append({"id": item["id"], "time": item["time"], "model": item["model"], "kind": item["request"]["kind"],
                           "prompt": item["request"]["prompt"], "restored": item["restored"],
                           "has_arrays": file.with_suffix(".npz").exists()})
        return result

    @app.get("/api/interventions/{identifier}")
    def intervention_result(identifier: str):
        return trace.read(record_path("interventions", identifier))

    @app.get("/api/interventions/{identifier}/export")
    def intervention_export(identifier: str):
        path = record_path("interventions", identifier, ".npz")
        if not path.is_file():
            raise FileNotFoundError("Esta ejecución no contiene un archivo de deltas de vocabulario.")
        return FileResponse(path, filename=f"intervencion-{identifier}.npz", media_type="application/octet-stream")

    @app.post("/api/ltdm")
    def ltdm_route(request: LTDMRequest):
        acquire()
        try:
            require()
            return trajectories(engine, request)
        finally:
            lock.release()

    @app.post("/api/experiments")
    def create_experiment(request: Dataset):
        acquire()
        try:
            require()
            identifier = uuid.uuid4().hex
            path = record_path("experiments", identifier)
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {"id": identifier, "model": engine.arch["key"], "revision": engine.arch["revision"],
                    "runtime": {"torch": torch.__version__, "transformers": transformers_version},
                    "seed": request.seed, "max_new": request.max_new, "rows": parse_dataset(request)}
            trace.atomic(path, data)
            return data
        finally:
            lock.release()

    @app.get("/api/experiments")
    def all_experiments():
        return [dict(id=state["id"], model=state["model"]) for state in
                (trace.read(path) for path in sorted((DATA / "experiments").glob("*.json")))]

    @app.get("/api/experiments/{identifier}")
    def get_experiment(identifier: str):
        return trace.read(record_path("experiments", identifier))

    @app.post("/api/experiments/{identifier}/next")
    def next_case(identifier: str):
        acquire()
        try:
            require()
            with experiment_io:
                path = record_path("experiments", identifier)
                state = trace.read(path)
                if (state["model"], state["revision"]) != (engine.arch["key"], engine.arch["revision"]):
                    raise ValueError("Carga el modelo y revisión registrados.")
                row = next((row for row in state["rows"] if "answer" not in row), None)
                if row is not None:
                    started = time.perf_counter()
                    row.update(experiment_case(engine, row, state))
                    row["elapsed_ms"] = (time.perf_counter() - started) * 1000
                    trace.atomic(path, state)
                return state
        finally:
            lock.release()

    @app.post("/api/experiments/{identifier}/label")
    def label_case(identifier: str, request: Label):
        with experiment_io:
            path = record_path("experiments", identifier)
            state = trace.read(path)
            if request.index >= len(state["rows"]) or "answer" not in state["rows"][request.index]:
                raise ValueError("Ejemplo pendiente o inexistente.")
            state["rows"][request.index]["correct"] = request.correct
            trace.atomic(path, state)
            return state

    @app.get("/api/experiments/{identifier}/report")
    def report(identifier: str):
        state = trace.read(record_path("experiments", identifier))
        return group_report(state["rows"], state["seed"])

    @app.get("/api/experiments/{identifier}/export")
    def export_experiment(identifier: str):
        path = record_path("experiments", identifier)
        return Response(path.read_bytes(), media_type="application/json",
                        headers={"Content-Disposition": f"attachment; filename=experiment-{identifier}.json"})
