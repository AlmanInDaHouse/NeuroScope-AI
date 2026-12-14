import gc
import threading

import numpy as np
import psutil
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

from neuroscope import ltdm, registry, tensors, trace
from neuroscope.api import create_app
from neuroscope.inference import Capture, Run, generate, logits_step, prepare
from neuroscope.model import Engine
from neuroscope.research import Intervention, LTDMRequest, experiment_case, intervene, lens, trajectories


class FixtureTokenizer:
    chat_template = None

    def encode(self, text):
        return [ord(c) % 29 + 2 for c in text[:12]]

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return str(ids)
        return [str(i) for i in ids]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.convert_ids_to_tokens(ids))


@pytest.fixture(params=["qwen2", "gpt2"])
def tiny(request):
    torch.manual_seed(21)
    if request.param == "qwen2":
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
                              num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                              max_position_embeddings=64, tie_word_embeddings=True, eos_token_id=1,
                              attn_implementation="eager"))
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=4,
                                         n_positions=64, eos_token_id=1, attn_implementation="eager"))
    engine = Engine()
    engine.from_model(model, FixtureTokenizer(), request.param)
    return engine


@pytest.fixture(scope="module")
def pretrained():
    choice = next((item for item in registry.catalog() if item["model"] == registry.DEFAULT), None)
    if choice is None:
        pytest.skip("Descarga el Safetensors de Qwen para ejecutar estos tests.")
    engine = Engine()
    engine.load(choice["key"])
    yield engine
    engine.unload()


def hooks(engine):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in engine.model.modules())


@torch.inference_mode()
def science(engine, ids):
    native = engine.model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
    same_path = logits_step(engine, ids, output_attentions=True).logits[0, -1]
    request = Run(prompt="demo", max_new=2, profile="RESEARCH")
    before = hooks(engine)
    with Capture(engine, request) as capture:
        instrumented = logits_step(engine, ids, output_attentions=True)
    assert hooks(engine) == before
    torch.testing.assert_close(same_path, instrumented.logits[0, -1], rtol=0, atol=0)
    torch.testing.assert_close(native, instrumented.logits[0, -1], rtol=1e-5, atol=1.5e-5)
    attention = capture.arrays["L0.attention"]
    np.testing.assert_allclose(attention.sum(-1), 1, atol=1e-6, rtol=0)
    assert np.triu(attention, k=1).max() == 0
    residual = capture.arrays[f"L{len(engine.blocks)-1}.residual"][0, -1]
    projected = lens(engine, torch.from_numpy(residual))
    torch.testing.assert_close(projected, instrumented.logits[0, -1], rtol=1e-5, atol=1.5e-5)
    assert len([event for event in capture.events if event["name"].endswith(".residual")]) == len(engine.blocks)
    names = engine.arch["tensors"]
    name = engine.arch["embedding"] + ".weight"
    assert "lm_head.weight" in names[name]["aliases"]
    assert sum(value["elements"] for value in names.values()) == engine.arch["elements"] + names[name]["elements"]
    coord = tensors.coordinate(engine.parameters[name], [1, 2])
    assert coord["value"] == engine.model.get_input_embeddings().weight[1, 2].item()
    assert tensors.sample(engine.parameters[name], 16)["values"][0][0] == engine.parameters[name][0, 0].item()
    return {"unhooked_same_path_delta": float((same_path - instrumented.logits[0, -1]).abs().max()),
            "full_sequence_delta": float((native - instrumented.logits[0, -1]).abs().max()),
            "lens_delta": float((instrumented.logits[0, -1] - projected).abs().max()), "hooks_after": hooks(engine)}


def test_tiny_scientific_contract(tiny):
    science(tiny, [2, 4, 9, 6])


def test_tiny_intervention_restoration(tiny, monkeypatch, tmp_path):
    monkeypatch.setattr("neuroscope.research.DATA", tmp_path)
    for kind in ("neuron", "head", "scale", "replace", "patch", "weight"):
        req = Intervention(prompt="Madrid", kind=kind, index=0, source="Paris", value=1.5, max_new=1,
                           tensor=tiny.arch["embedding"] + ".weight", coordinates=[2, 0])
        before = hooks(tiny)
        result = intervene(tiny, req)
        assert result["restored"] and result["restoration_max_abs"] == 0
        assert hooks(tiny) == before


def test_ltdm_known_vectors():
    pts = np.array([[0, 0], [1, 0], [1, 1], [1, 1]])
    data = ltdm.trajectory(pts)
    assert data[0]["step_norm"] is None
    assert data[2]["turn_angle_rad"] == pytest.approx(np.pi / 2)
    assert data[2]["cos_dir"] == 0
    assert data[3]["turn_angle_rad"] is None
    assert data[3]["cumulative_length"] == 2
    assert ltdm.compare([pts, pts])[0]["layers"][0]["cosine_distance"] is None
    assert ltdm.compare([pts, pts])[0]["layers"][2]["euclidean"] == 0
    coordinates, variance = ltdm.joint_pca([pts, pts])
    assert sum(variance) == pytest.approx(1)
    assert coordinates[0] == coordinates[1]


def test_tensor_statistics():
    x = torch.tensor([[0., -2., 4.], [float("inf"), float("nan"), 2.]])
    stats = tensors.statistics(x)
    assert (stats["min"], stats["max"], stats["mean"]) == (-2, 4, 1)
    assert (stats["nan"], stats["inf"], stats["near_zero"], stats["l1"]) == (1, 1, 1, 8)
    assert stats["std"] == pytest.approx(np.std([0, -2, 4, 2]))
    with pytest.raises(ValueError):
        tensors.coordinate(x, [-1, 0])


def test_rest_websocket_and_replay(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "TRACES", tmp_path)
    client = TestClient(create_app(tiny))
    payload = {"prompt": "hola", "max_new": 3, "profile": "RESEARCH"}
    assert client.post("/api/runs", json={**payload, "max_new": 33}).status_code == 422
    assert client.post("/api/runs", json=payload, headers={"origin": "http://example.test"}).status_code == 403
    assert client.get("/api/traces/wrong").status_code == 422
    before = hooks(tiny)
    started = client.post("/api/runs", json=payload)
    assert started.status_code == 202
    ident = started.json()["id"]
    frames = []
    with client.websocket_connect(f"/api/live/{ident}") as ws:
        while True:
            data = ws.receive_json()
            if "done" in data:
                assert data["done"]["status"] == "completed"
                break
            frames.append(data)
    assert client.get(f"/api/traces/{ident}").json()["frames"] == frames
    assert frames[0]["phase"] == "prefill"
    if len(frames) > 1:
        assert frames[1]["phase"] == "decode"
        assert frames[1]["forward_ids"] == [frames[0]["token"]]
        assert frames[1]["kv_tokens"] == frames[0]["kv_tokens"] + 1
    assert hooks(tiny) == before
    assert client.get(f"/api/traces/{ident}/0/tensor", params={"name": "L0.attention"}).status_code == 200
    head = client.get(f"/api/traces/{ident}/0/attention", params={"query": 0}).json()
    assert head["sum"] == pytest.approx(1, abs=1e-6)
    assert head["connections"] == [{"position": 0, "weight": 1.0}]
    activation = client.get(f"/api/traces/{ident}/0/activation", params={"name": "L0.activación_mlp"})
    assert activation.status_code == 200
    assert all(item["value"] > 0 for item in activation.json()["positive"])
    assert all(item["value"] < 0 for item in activation.json()["negative"])
    assert client.get(f"/api/traces/{ident}/0/lens").status_code == 200
    name = tiny.arch["embedding"] + ".weight"
    direct = tiny.parameters[name][0, 1].item()
    result = client.get("/api/tensor/value", params=[("name", name), ("at", "0"), ("at", "1")])
    assert result.json()["value"] == direct
    assert client.post("/api/model/load", json={"key": "../../outside"}).status_code == 422


def test_experiment_resume_and_export(tiny, monkeypatch, tmp_path):
    monkeypatch.setattr("neuroscope.research.DATA", tmp_path)
    client = TestClient(create_app(tiny))
    payload = {"format": "csv", "data": "prompt,group,difficulty\nMadrid,uno,A\nParis,dos,A", "max_new": 1}
    response = client.post("/api/experiments", json=payload)
    assert response.status_code == 200
    url = "/api/experiments/" + response.json()["id"]
    first = client.post(url + "/next").json()
    assert "answer" in first["rows"][0]
    assert "answer" not in first["rows"][1]
    assert client.get(url).json() == first
    assert client.post(url + "/label", json={"index": 0, "correct": True}).status_code == 200
    second = client.post(url + "/next").json()
    assert second["rows"][0]["correct"]
    assert second["rows"][1]["feature_time"] == "prefill"
    assert client.get(url + "/report").json()["labeled"] == 1
    assert client.get(url + "/export").json() == second


def test_cancellation_and_repeat_cleanup(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "TRACES", tmp_path)
    request = Run(prompt="repeat", max_new=2)
    ids, stopped = prepare(tiny, request)
    stop = threading.Event()
    stop.set()
    generate(tiny, request, ids, stopped, stop)
    assert trace.finish(stopped)["status"] == "cancelled"
    assert trace.finish(stopped)["steps"] == 0
    assert hooks(tiny) == 0
    outputs = []
    for _ in range(6):
        ids, path = prepare(tiny, request)
        generate(tiny, request, ids, path, threading.Event())
        outputs.append(np.load(path / "0.npz", allow_pickle=False)["logits"])
        assert hooks(tiny) == 0
        if len(outputs) == 2:
            gc.collect()
            baseline_rss = psutil.Process().memory_info().rss
    gc.collect()
    assert psutil.Process().memory_info().rss - baseline_rss < 64 * 2**20
    for values in outputs:
        np.testing.assert_array_equal(values, outputs[0])


@pytest.mark.pretrained
def test_pretrained_fidelity(pretrained):
    from neuroscope.inference import tokenize
    ids = tokenize(pretrained, "¿Cuál es la capital de España?", True)
    output = science(pretrained, ids)
    print(output)
    assert len(pretrained.blocks) == 24
    assert pretrained.arch["elements"] == 494032768
    assert pretrained.arch["dtype"] == "torch.float32"


@pytest.mark.pretrained
def test_pretrained_generation_and_research(pretrained, tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "TRACES", tmp_path / "traces")
    monkeypatch.setattr("neuroscope.research.DATA", tmp_path)
    req = Run(prompt="¿Cuál es la capital de España?", max_new=12, profile="RESEARCH")
    ids, path = prepare(pretrained, req)
    generate(pretrained, req, ids, path, threading.Event())
    assert "Madrid" in trace.finish(path)["text"]
    assert hooks(pretrained) == 0
    assert trace.read(path / "1.json")["phase"] == "decode"
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    for step, length in [(0, len(ids)), (1, 1)]:
        with np.load(path / f"{step}.npz", allow_pickle=False) as data:
            q = torch.from_numpy(data["L0.q_proj"]).view(1, length, 14, 64).transpose(1, 2)
            k = torch.from_numpy(data["L0.k_proj"]).view(1, length, 2, 64).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, torch.from_numpy(data["RoPE.cos"]), torch.from_numpy(data["RoPE.sin"]))
            np.testing.assert_array_equal(data["L0.q_rotary"], q.numpy())
            np.testing.assert_array_equal(data["L0.k_cache_new"], k.numpy())
            np.testing.assert_array_equal(data["L0.v_cache_new"],
                                          data["L0.v_proj"].reshape(1, length, 2, 64).transpose(0, 2, 1, 3))
    with torch.inference_mode():
        prefill = logits_step(pretrained, ids)
        decode = logits_step(pretrained, trace.read(path / "1.json")["forward_ids"], prefill.past_key_values)
        layer = decode.past_key_values.layers[0]
        np.testing.assert_array_equal(trace.cache_history(path, 1, "L0.k_cache_history"), layer.keys.numpy())
        np.testing.assert_array_equal(trace.cache_history(path, 1, "L0.v_cache_history"), layer.values.numpy())
    res = intervene(pretrained, Intervention(prompt=req.prompt, kind="head", max_new=1, layer=0))
    assert res["restored"] and res["restoration_max_abs"] == 0
    assert res["kl_baseline_experimental"] > 0
    with np.load(tmp_path / "interventions" / f"{res['id']}.npz", allow_pickle=False) as report:
        np.testing.assert_array_equal(report["experimental_logits"] - report["baseline_logits"], report["delta_logits"])
        np.testing.assert_array_equal(report["experimental_probabilities"] - report["baseline_probabilities"], report["delta_probabilities"])
    comparison = trajectories(pretrained, LTDMRequest(prompts=[{"prompt": req.prompt}, {"prompt": "¿Capital de Francia?"}]))
    assert len(comparison["series"][0]["metrics"]) == 25
    assert comparison["pairs"][0]["layers"][-1]["euclidean"] > 0
    case = experiment_case(pretrained, {"prompt": req.prompt}, {"max_new": 12})
    assert case["feature_time"] == "prefill" and "Madrid" in case["answer"]
