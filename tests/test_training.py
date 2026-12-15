import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuroscope import registry, training as t
from neuroscope.api import create_app
from neuroscope.model import Engine


class Chars:
    chat_template = None
    eos_token_id = 1

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % 29 + 2 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return ' '.join(map(str, ids))


@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, 'DATA', tmp_path)
    torch.manual_seed(34)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, tie_word_embeddings=True, attn_implementation='eager'))
    engine = Engine()
    engine.from_model(model, Chars(), 'tiny')
    return engine


def config():
    return t.Tune(examples=[{'prompt':'aaa', 'answer':'bbb'}], probe='xyz', steps=6, layers=2, lr=.01)


def test_loss_is_answer_only(small):
    pairs, _ = t.prepare(small, config())
    x,y = pairs[0]
    assert y[-1] == 1
    ids = torch.tensor([x+y])
    labels = ids.clone()
    labels[:, :len(x)] = -100
    reference = small.model(ids, labels=labels, use_cache=False).loss
    torch.testing.assert_close(t.loss_for(small, pairs[0]), reference)


def test_lora_trace_and_reuse(small, tmp_path):
    api = TestClient(create_app(small))
    original = {k:v.clone() for k,v in small.model.state_dict().items()}
    baseline = t.answer(small, 'xyz')
    response = api.post('/api/training', json=config().model_dump())
    assert response.status_code == 202
    key = response.json()['id']
    for _ in range(500):
        if not api.get('/api/status').json()['busy']:
            break
        time.sleep(.025)
    job = api.get('/api/training').json()['current']
    assert job['status'] == 'completed', job
    assert api.get('/api/training/'+key).json() == job
    assert job['frames'][-1]['loss'] < job['frames'][0]['loss']
    layers = job['frames'][-1]['layers']
    assert layers[0]['shift'] == layers[0]['delta'] == 0
    assert layers[-1]['gradient'] > 0 and layers[-1]['shift'] > 0
    weights = load_file(str(tmp_path/'training'/key/'adapter.safetensors'))
    delta = sum((weights[k[:-1]+'B'] @ weights[k]).square().sum() for k in weights
                if k.startswith('model.layers.2.') and k.endswith('.A'))
    assert layers[-1]['delta'] == pytest.approx(delta.sqrt().item(), rel=1e-5)
    path = 'model.layers.2.self_attn.q_proj'
    prefix = f'/api/training/{key}/weight?layer=2&projection=q_proj&row=0&col=1&step='
    for step in (1, 6):
        result = api.get(prefix + str(step)).json()
        saved = weights if step == 6 else load_file(str(tmp_path/'training'/key/'step-1.safetensors'))
        correct = (saved[path+'.B'] @ saved[path+'.A'])[0, 1].item()
        assert result['delta'] == pytest.approx(correct, abs=1e-8)
        assert result['effective'] == pytest.approx(small.parameters[path+'.weight'][0,1].item() + correct)
    assert api.get(prefix + '7').status_code == 422
    with t.adapted(small, weights):
        response = t.answer(small, 'xyz')
    result = api.post('/api/training/'+key+'/compare', json={'prompt':'xyz'}).json()
    assert result == dict(base=baseline, tuned=response, provenance='REAL')
    assert all(torch.equal(v,original[k]) for k,v in small.model.state_dict().items())
    assert all(p.requires_grad and p.grad is None for p in small.model.parameters())
    assert not any(m._forward_hooks for m in small.model.modules())
    small.arch['key'] = 'another'
    assert api.post('/api/training/'+key+'/compare', json={'prompt':'xyz'}).status_code == 422


def test_cancel_and_failure_restore(small, tmp_path):
    spec = config()
    args = t.prepare(small, spec)
    event = threading.Event()
    def cancel(**state):
        if state.get('frames'):
            event.set()
    assert t.train(small, spec, *args, tmp_path, event, cancel) == 'cancelled'
    assert not (tmp_path/'adapter.safetensors').exists()
    with pytest.raises(RuntimeError):
        with t.adapted(small, t.factors(small, 2, 4, 17)):
            raise RuntimeError('interrupted')
    assert not any(m._forward_hooks for m in small.model.modules())
    assert all(p.requires_grad for p in small.model.parameters())


def test_limits(small):
    api = TestClient(create_app(small))
    for bad in [{'layers':4}, {'steps':129}, {'lr':0}, {'examples':[]}, {'probe':' '*3},
                {'examples':[dict(prompt='x',answer='z'*31)]}]:
        assert api.post('/api/training', json={**config().model_dump(), **bad}).status_code == 422
        assert not api.get('/api/status').json()['busy']
