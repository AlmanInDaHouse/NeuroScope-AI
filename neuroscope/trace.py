import json
import shutil
import uuid
from datetime import datetime, timezone

import numpy as np

from .registry import DATA, inside

TRACES = DATA / "traces"
QUOTA = 2 ** 30


def atomic(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    part.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def location(trace_id):
    try:
        if uuid.UUID(trace_id).hex != trace_id:
            raise ValueError()
    except ValueError:
        raise ValueError("Identificador de traza inválido.") from None
    path = inside(TRACES, TRACES / trace_id)
    if not (path / "meta.json").is_file():
        raise FileNotFoundError("Traza inexistente.")
    return path


def create(meta, estimate):
    check_space(TRACES, estimate, QUOTA)
    trace_id = uuid.uuid4().hex
    path = TRACES / trace_id
    path.mkdir()
    atomic(path / "meta.json", {"id": trace_id, "version": 1,
                               "created": datetime.now(timezone.utc).isoformat(), **meta})
    return path


def check_space(root, estimate, quota):
    root.mkdir(parents=True, exist_ok=True)
    used = sum(path.stat().st_size for path in root.glob("**/*") if path.is_file())
    if used + estimate > quota or shutil.disk_usage(root).free < estimate + 2 ** 28:
        raise ValueError("Cuota de almacenamiento o espacio de disco insuficiente.")


def save_arrays(path, arrays, compress=False):
    partial = path.with_suffix(".partial")
    write = np.savez_compressed if compress else np.savez
    with partial.open("wb") as file:
        write(file, **arrays)
    partial.replace(path)


def save_step(path, frame, arrays):
    index = frame["step"]
    if arrays:
        save_arrays(path / f"{index}.npz", arrays)
    atomic(path / f"{index}.json", frame)


def list_traces():
    if not TRACES.exists():
        return []
    return [read(path) for path in sorted(TRACES.glob("*/meta.json"),
                                         key=lambda path: path.stat().st_mtime, reverse=True)[:100]]


def finish(path):
    terminal = path / "done.json"
    return read(terminal) if terminal.exists() else None


def cache_history(path, step, name):
    source = name.replace("_history", "_new")
    chunks = []
    for index in range(step + 1):
        with np.load(path / f"{index}.npz", allow_pickle=False) as arrays:
            if source not in arrays.files:
                raise ValueError("La traza no contiene las entradas K/V para reconstruir esta ventana.")
            chunks.append(arrays[source])
    window = np.concatenate(chunks, axis=2)
    if window.shape[2] != read(path / f"{step}.json")["kv_tokens"]:
        raise ValueError("El historial no cubre toda la ventana de caché observada.")
    return window
