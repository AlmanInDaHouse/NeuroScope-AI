import argparse
import json
import threading
import time

import psutil
import torch

from . import trace
from .api import Engine
from .inference import Run, generate, prepare
from .registry import AVAILABLE, catalog


def benchmark(tokens):
    item = next((entry for entry in catalog() if entry["model"] == AVAILABLE[0]), None)
    if item is None:
        raise SystemExit("Descarga Qwen2.5-0.5B-Instruct.")
    engine = Engine()
    process = psutil.Process()
    peak = [0]
    stop = threading.Event()

    def monitor():
        while not stop.wait(.025):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = threading.Thread(target=monitor)
    thread.start()
    runs = []
    try:
        started = time.perf_counter()
        arch = engine.load(item["key"])
        load_s = time.perf_counter() - started
        for profile in ("LIGHT", "STANDARD", "RESEARCH"):
            request = Run(prompt="¿Cuál es la capital de España?", max_new=tokens, profile=profile)
            ids, path = prepare(engine, request)
            generate(engine, request, ids, path, threading.Event())
            result = trace.finish(path)
            if result["status"] != "completed":
                raise RuntimeError(result)
            times = [trace.read(path / f"{step}.json")["elapsed_ms"] for step in range(result["steps"])]
            runs.append({"profile": profile, "prompt_tokens": len(ids), "ttft_forward_ms": times[0],
                         "median_decode_forward_ms": sorted(times[1:])[len(times[1:])//2] if len(times) > 1 else None,
                         "effective_tokens_per_s": result["steps"] * 1000 / result["elapsed_ms"],
                         "trace_bytes": sum(file.stat().st_size for file in path.iterdir()), **result})
    finally:
        stop.set()
        thread.join()
    return {"model": arch["key"], "torch": torch.__version__, "load_seconds": load_s,
            "peak_rss_bytes": peak[0], "threads": torch.get_num_threads(), "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=12)
    print(json.dumps(benchmark(parser.parse_args().tokens), indent=2))
