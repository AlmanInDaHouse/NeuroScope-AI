import asyncio
import csv
import io
import os
import threading

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import registry, trace, tensors
from .backends import inventory
from .inference import Run, generate, prepare
from .model import Engine, memory

torch.set_num_threads(max(1, int(os.environ.get("NEUROSCOPE_THREADS", "4"))))


class ModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=250)


def create_app(engine=None):
    allowed = ["localhost", "127.0.0.1"] + (["testserver"] if engine is not None else [])
    engine = Engine() if engine is None else engine
    app = FastAPI(title="NeuroScope", version="0.1.0")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed)
    lock = threading.Lock()
    current = {}
    download = {}
    download_stop = threading.Event()
    download_lock = threading.Lock()

    @app.middleware("http")
    async def enforce_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != f"http://{request.headers.get('host')}":
            return JSONResponse({"detail": "Origen no permitido."}, status_code=403)
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if length and (not length.isdecimal() or int(length) > 65536):
                return JSONResponse({"detail": "Solicitud demasiado grande."}, status_code=413)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def invalid(_request, exception):
        return JSONResponse({"detail": str(exception)}, status_code=422)

    @app.exception_handler(FileNotFoundError)
    async def missing(_request, exception):
        return JSONResponse({"detail": str(exception)}, status_code=404)

    def require():
        if engine.model is None:
            raise HTTPException(409, "Carga un modelo.")

    def acquire():
        if not lock.acquire(False):
            raise HTTPException(409, "El motor está ocupado.")

    @app.get("/api/status")
    def status():
        return {**memory(), "model": engine.arch["key"] if engine.arch else None,
                "dtype": engine.arch["dtype"] if engine.arch else None, "busy": lock.locked(),
                "run": current.get("id"), "service": "NeuroScope", "pid": os.getpid()}

    @app.get("/api/models")
    def models():
        return {"local": registry.catalog(), "curated": registry.AVAILABLE, "download": dict(download)}

    @app.get("/api/backends")
    def backends():
        return inventory()

    @app.post("/api/download", status_code=202)
    def begin_download(request: ModelRequest):
        if not registry.IDENTIFIER.fullmatch(request.key) or any(p in (".", "..") for p in request.key.split("/")):
            raise ValueError("Identificador de modelo inválido.")
        if not download_lock.acquire(False):
            raise HTTPException(409, "Ya hay una descarga.")
        download_stop.clear()
        download.clear()
        download.update(status="running", model=request.key)

        def task():
            try:
                result = registry.download(request.key, download_stop, lambda file, received, total:
                                           download.update(file=file, received=received, total=total))
                download.update(status="completed" if result else "cancelled", key=result)
            except Exception as exc:
                download.update(status="error", error=str(exc))
            finally:
                download_lock.release()
        threading.Thread(target=task, daemon=True).start()
        return dict(download)

    @app.post("/api/download/stop")
    def cancel_download():
        download_stop.set()
        return {"requested": True}

    @app.post("/api/model/load")
    def load(request: ModelRequest):
        acquire()
        try:
            if engine.arch and engine.arch["key"] == request.key:
                return engine.arch
            directory = registry.inside(registry.MODELS, registry.MODELS / request.key)
            if not (directory / "config.json").is_file():
                raise FileNotFoundError("Modelo local inexistente.")
            return engine.load(request.key)
        finally:
            lock.release()

    @app.post("/api/model/unload")
    def unload():
        acquire()
        try:
            engine.unload()
            return {"unloaded": True}
        finally:
            lock.release()

    @app.get("/api/architecture")
    def architecture():
        require()
        return engine.arch

    def parameter(name):
        param = engine.parameters.get(name)
        if param is None:
            raise HTTPException(404, "Tensor inexistente.")
        return param

    @app.get("/api/tensor")
    def tensor(name: str, limit: int = Query(1024, ge=4, le=4096)):
        return tensors.sample(parameter(name), limit)

    @app.get("/api/tensor/statistics")
    def stats(name: str):
        acquire()
        try:
            return tensors.statistics(parameter(name))
        finally:
            lock.release()

    @app.get("/api/tensor/value")
    def value(name: str, at: list[int] = Query(max_length=8)):
        return tensors.coordinate(parameter(name), at)

    @app.get("/api/tensor/fragment")
    def fragment(name: str, row: int = Query(0, ge=0), col: int = Query(0, ge=0),
                 width: int = Query(16, ge=1, le=32), height: int = Query(16, ge=1, le=32)):
        data = parameter(name)
        if data.ndim == 1:
            data = data.unsqueeze(0)
        if data.ndim != 2 or row >= data.shape[0] or col >= data.shape[1]:
            raise ValueError("El fragmento queda fuera de las dimensiones del tensor.")
        values = data[row:row+height, col:col+width].detach().tolist()
        return {"rows": list(range(row, row + len(values))), "cols": list(range(col, col + len(values[0]))),
                "values": [[tensors.scalar(value) for value in line] for line in values],
                "represented": len(values) * len(values[0]), "total": data.numel(),
                "method": "Fragmento contiguo", "provenance": "REAL"}

    @app.get("/api/tensor/export")
    def export(name: str):
        sample = tensors.sample(parameter(name))
        data = io.StringIO()
        writer = csv.writer(data)
        writer.writerow(["row", "column", "value"])
        for row, values in zip(sample["rows"], sample["values"]):
            writer.writerows((row, col, value) for col, value in zip(sample["cols"], values))
        return Response(data.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=tensor.csv"})

    @app.get("/api/neuron")
    def neuron(layer: int = Query(ge=0), index: int = Query(ge=0)):
        acquire()
        try:
            require()
            if layer >= len(engine.blocks):
                raise ValueError("Capa fuera de rango.")
            a = engine.adapter
            base = f"{a.blocks}.{layer}.{a.mlp}."
            directions = {"gate_proj": 0, "up_proj": 0, "down_proj": 1, "c_fc": 1, "c_proj": 0}
            result = {}
            for name, axis in directions.items():
                full = f"{base}{name}.weight"
                param = engine.parameters.get(full)
                if param is None:
                    continue
                if index >= param.shape[axis]:
                    raise ValueError("Neurona fuera de rango.")
                bias = engine.parameters.get(f"{base}{name}.bias") if name not in ("down_proj", "c_proj") else None
                result[full] = {"axis": axis, "sample": tensors.sample(param.select(axis, index)), "bias":
                                tensors.scalar(bias[index]) if bias is not None else None}
            return {"layer": layer, "neuron": index, "connections": result, "provenance": "REAL"}
        finally:
            lock.release()

    @app.post("/api/runs", status_code=202)
    def run(request: Run):
        acquire()
        try:
            require()
            ids, path = prepare(engine, request)
            stop = threading.Event()
            current.update(id=path.name, stop=stop)

            def work():
                try:
                    generate(engine, request, ids, path, stop)
                finally:
                    current.clear()
                    lock.release()
            threading.Thread(target=work, daemon=True).start()
        except BaseException:
            current.clear()
            lock.release()
            raise
        return trace.read(path / "meta.json")

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str):
        running = dict(current)
        if running.get("id") != run_id:
            raise HTTPException(409, "La ejecución ya terminó.")
        running["stop"].set()
        return {"requested": True}

    @app.get("/api/traces")
    def traces():
        return trace.list_traces()

    @app.get("/api/traces/{run_id}")
    def get_trace(run_id: str):
        path = trace.location(run_id)
        return {"meta": trace.read(path / "meta.json"), "done": trace.finish(path),
                "frames": [trace.read(part) for part in sorted(path.glob("[0-9]*.json"), key=lambda p: int(p.stem))]}

    @app.get("/api/traces/{run_id}/{step}/tensor")
    def captured(run_id: str, step: int, name: str, head: int = Query(0, ge=0), position: int = Query(-1, ge=-1)):
        directory = trace.location(run_id)
        if not 0 <= step < 32 or not (directory / f"{step}.json").exists():
            raise FileNotFoundError("Paso de traza inexistente.")
        file = directory / f"{step}.npz"
        history = name.endswith((".k_cache_history", ".v_cache_history"))
        if history:
            data = trace.cache_history(directory, step, name)
        else:
            with np.load(file, allow_pickle=False) as arrays:
                if name not in arrays.files:
                    raise HTTPException(404, "Captura no disponible.")
                data = arrays[name]
        has_head = data.ndim == 4
        if has_head:
            if head >= data.shape[1]:
                raise ValueError("Cabeza fuera de rango.")
            data = data[0, head]
        if data.ndim == 3:
            data = data[0]
            if position != -1:
                if position >= data.shape[0]:
                    raise ValueError("Posición fuera de rango para este paso.")
                data = data[position]
        events = trace.read(directory / f"{step}.json")["events"]
        provenance = ("DERIVED" if history else
                      next((event.get("stored_provenance", "REAL") for event in events if event["name"] == name), "REAL"))
        sample = tensors.sample(torch.from_numpy(data), 4096)
        return {"shape": list(data.shape), "sample": {**sample, "provenance": provenance},
                "head": head if has_head else None, "provenance": provenance}

    @app.get("/api/traces/{run_id}/{step}/activation")
    def activation(run_id: str, step: int, name: str, position: int = Query(-1, ge=-1)):
        file = trace.location(run_id) / f"{step}.npz"
        with np.load(file, allow_pickle=False) as arrays:
            if name not in arrays.files:
                raise HTTPException(404, "Captura no disponible.")
            array = arrays[name]
            if array.ndim != 3 or position >= array.shape[1]:
                raise ValueError("Se necesita una captura [batch, token, característica] y una posición válida.")
            vector = array[0, position]
            finite = np.flatnonzero(np.isfinite(vector))
            sorted_ids = finite[np.argsort(vector[finite], kind="stable")]
            def ranked(ids):
                return [{"index": int(i), "value": float(vector[i])} for i in ids]
            return {"shape": list(array.shape), "position": position % array.shape[1],
                    "positive": ranked(sorted_ids[vector[sorted_ids] > 0][-12:][::-1]),
                    "negative": ranked(sorted_ids[vector[sorted_ids] < 0][:12]),
                    "statistics": tensors.statistics(torch.from_numpy(vector)),
                    "sample": tensors.sample(torch.from_numpy(vector)), "provenance": "DERIVED"}

    @app.get("/api/traces/{run_id}/{step}/attention")
    def attention_summary(run_id: str, step: int, head: int = Query(0, ge=0), query: int = Query(-1, ge=-1)):
        directory = trace.location(run_id)
        layer = trace.read(directory / "meta.json")["request"]["layer"]
        frame = trace.read(directory / f"{step}.json")
        name = f"L{layer}.attention"
        with np.load(directory / f"{step}.npz", allow_pickle=False) as arrays:
            if name not in arrays.files:
                raise HTTPException(404, "La traza no contiene el tensor de atención.")
            data = arrays[name]
        if head >= data.shape[1] or query >= data.shape[2]:
            raise ValueError("Cabeza o query fuera de rango.")
        values = data[0, head, query].astype(np.float64)
        allowed = values > 0
        top = np.argsort(-values, kind="stable")[:8]
        position = frame["positions"][query]
        key_positions = np.arange(frame["kv_tokens"] - len(values), frame["kv_tokens"])
        return {"query": position, "head": head, "sum": float(values.sum()),
                "entropy": -float((values[allowed] * np.log(values[allowed])).sum()),
                "future_keys": key_positions[key_positions > position].tolist(),
                "connections": [{"position": int(key_positions[i]), "weight": float(values[i])}
                                for i in top if values[i] > 0], "provenance": "DERIVED"}

    @app.websocket("/api/live/{run_id}")
    async def stream(ws: WebSocket, run_id: str):
        origin = ws.headers.get("origin")
        if origin and origin != f"http://{ws.headers.get('host')}":
            await ws.close(code=1008)
            return
        try:
            path = trace.location(run_id)
        except (ValueError, FileNotFoundError):
            await ws.close(code=1008)
            return
        await ws.accept()
        cursor = 0
        try:
            while True:
                frame = path / f"{cursor}.json"
                if frame.exists():
                    await ws.send_text(frame.read_text(encoding="utf-8"))
                    cursor += 1
                    continue
                final = trace.finish(path)
                if final and cursor >= final["steps"]:
                    await ws.send_json({"done": final})
                    await ws.close()
                    return
                if not final and current.get("id") != run_id:
                    await ws.send_json({"done": {"status": "interrupted", "steps": cursor}})
                    await ws.close()
                    return
                await asyncio.sleep(.075)
        except (WebSocketDisconnect, RuntimeError, OSError):
            return

    from .training import install as install_training
    install_training(app, engine, acquire, lock, require)
    from .research import install
    install(app, engine, acquire, lock, require)
    dist = registry.ROOT / "frontend" / "dist"
    if (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(dist / "index.html")
    return app


app = create_app()
