from importlib.util import find_spec
from typing import Protocol


INSTRUMENTATION = {
    "supports_inference": True, "supports_hidden_states": True,
    "supports_attention": True, "supports_forward_hooks": True,
    "supports_interventions": True, "supports_weight_inspection": True,
    "supports_kv_cache": True, "supports_full_trace": False,
}


class ModelBackend(Protocol):
    """Contrato de ciclo de vida para motores locales."""

    capabilities: dict[str, bool]

    def load(self, key: str) -> dict: ...
    def unload(self) -> None: ...


def inventory():
    return {
        "pytorch-cpu": {"installed": True, "status": "active", "capabilities": INSTRUMENTATION},
        **{
            name: {"installed": find_spec(package) is not None, "status": "unavailable",
                   "capabilities": dict.fromkeys(INSTRUMENTATION, False)}
            for name, package in {
                "onnxruntime": "onnxruntime", "onnxruntime-genai": "onnxruntime_genai",
                "directml": "torch_directml", "ryzen-ai-npu": "onnxruntime_genai",
            }.items()
        },
    }
