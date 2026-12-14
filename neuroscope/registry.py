import argparse
import hashlib
import re
import threading
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = DATA / "models"
DEFAULT = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
AVAILABLE = [DEFAULT, "openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-1.5B-Instruct"]
IDENTIFIER = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
FILENAMES = re.compile(r"[a-zA-Z0-9_.-]+")


def inside(root: Path, file: Path) -> Path:
    resolved = file.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Ruta fuera del directorio autorizado.")
    return resolved


def catalog():
    MODELS.mkdir(parents=True, exist_ok=True)
    found = []
    for config in MODELS.glob("*/config.json"):
        relative = config.parent.relative_to(MODELS).as_posix()
        if config.parent.resolve().is_relative_to(MODELS.resolve()):
            found.append({"key": relative, "model": relative, "revision": None})
    for config in MODELS.glob("*/*/config.json"):
        directory = config.parent
        if not directory.resolve().is_relative_to(MODELS.resolve()) or not re.fullmatch(r"[a-f0-9]{40}", directory.name):
            continue
        if (directory / "model.safetensors").exists() or (
            (directory / "model.safetensors.index.json").exists() and (directory / ".complete").exists()
        ):
            found.append({"key": directory.relative_to(MODELS).as_posix(),
                          "model": directory.parent.name.replace("--", "/", 1), "revision": directory.name})
    return sorted(found, key=lambda item: item["key"])


def download(model: str, cancel: threading.Event, update):
    if not IDENTIFIER.fullmatch(model) or any(part in (".", "..") for part in model.split("/")):
        raise ValueError("Usa un identificador de Hugging Face de tipo organización/modelo.")
    revision = REVISION if model == DEFAULT else "main"
    base = "https://huggingface.co"
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        response = client.get(f"{base}/api/models/{model}/revision/{revision}", params={"blobs": "true"})
        response.raise_for_status()
        info = response.json()
        revision = info["sha"]
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Revisión inesperada.")
        directory = inside(MODELS, MODELS / model.replace("/", "--") / revision)
        directory.mkdir(parents=True, exist_ok=True)
        files = [entry for entry in info["siblings"] if FILENAMES.fullmatch(entry["rfilename"]) and
                 (entry["rfilename"].endswith((".safetensors", ".json", ".model", ".tiktoken"))
                  or entry["rfilename"] in {"merges.txt", "LICENSE", "README.md"})]
        if not any(item["rfilename"].endswith(".safetensors") for item in files):
            raise ValueError("El repositorio no ofrece pesos Safetensors.")
        total = sum(item.get("size", 0) for item in files)
        completed = 0
        for entry in files:
            name, size = entry["rfilename"], entry.get("size")
            lfs = entry.get("lfs") or {}
            path = inside(directory, directory / name)
            partial = inside(directory, path.with_suffix(path.suffix + ".part"))
            if cancel.is_set():
                return None
            if path.exists() and size == path.stat().st_size:
                completed += size
                update(name, completed, total)
                continue
            digest = hashlib.sha256()
            with client.stream("GET", f"{base}/{model}/resolve/{revision}/{name}") as stream:
                stream.raise_for_status()
                with partial.open("wb") as target:
                    for chunk in stream.iter_bytes(chunk_size=1024 * 1024):
                        if cancel.is_set():
                            return None
                        digest.update(chunk)
                        target.write(chunk)
                        update(name, completed + target.tell(), total)
            actual = partial.stat().st_size
            if (size is not None and actual != size) or (lfs.get("sha256") and digest.hexdigest() != lfs["sha256"]):
                raise ValueError(f"El archivo {name} no coincide con los metadatos de la revisión.")
            partial.replace(path)
            completed += actual
        (directory / ".complete").touch()
        return directory.relative_to(MODELS).as_posix()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=DEFAULT)
    print(download(parser.parse_args().model, threading.Event(),
                   lambda name, count, total: print(f"\r{name:40} {count / 2**20:8.1f}/{total / 2**20:.1f} MiB", end="", flush=True)))
