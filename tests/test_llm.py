"""LLM roles with fake provider clients: tool loop, refusal handling, spec correction, adapter writing, usage."""
import json
from types import SimpleNamespace as NS

import pytest

from mt4sl_agent.llm import LLM, make_roles
from mt4sl_agent.tools import Tools

SPEC = {k: {'value': v, 'evidence': ['model.py:1']} for k, v in {
    'input_space': 'keypoints', 'extractor': 'MediaPipe Holistic', 'extractor_version': '0.8.11',
    'keypoint_layout': '27 points', 'normalization': 'shoulders', 'output_level': 'N1',
    'vocabulary_source': 'classes.txt', 'train_data_source': 'train.csv', 'weights': 'torch.load',
    'environment': 'python 3.9', 'run_command': 'python test.py'}.items()}


class FakeOpenAI:
    """Replays scripted assistant turns; each turn is a text or a list of (tool, args) calls."""

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, model, messages, tools, extra_body=None):
        self.seen.append(messages[-1])
        t = self.turns.pop(0)
        calls = None if isinstance(t, str) else [
            NS(id=f'c{i}', function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(t)]
        msg = NS(content=t if isinstance(t, str) else '', tool_calls=calls)
        return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=100, completion_tokens=10, cost=0.001,
                                                      model_extra={}))


class FakeAnthropic:
    def __init__(self, turns):
        self.turns, self.seen = list(turns), []
        self.messages = NS(create=self.create)
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.seen.append(kw)
        t = self.turns.pop(0)
        content = [NS(type='text', text=t)] if isinstance(t, str) else [
            NS(type='tool_use', id=f't{i}', name=n, input=a) for i, (n, a) in enumerate(t)]
        return NS(content=content, stop_reason='end_turn' if isinstance(t, str) else 'tool_use',
                  usage=NS(input_tokens=50, output_tokens=5, cache_read_input_tokens=0,
                           cache_creation_input_tokens=0))


@pytest.fixture
def repo(tmp_path):
    (tmp_path / 'sut').mkdir()
    (tmp_path / 'sut' / 'model.py').write_text('import torch\n')
    (tmp_path / 'sut' / 'clip.mp4').write_bytes(b'x')
    return tmp_path


@pytest.mark.parametrize('provider,fake', [('openrouter', FakeOpenAI), ('anthropic', FakeAnthropic)])
def test_analyst_uses_tools_refusals_and_correction(repo, provider, fake):
    client = fake([[('read_file', {'path': 'model.py'}), ('read_file', {'path': 'clip.mp4'})],
                   'not json at all',
                   '```json\n' + json.dumps(SPEC) + '\n```'])
    llm = LLM(provider, 'm', client=client)
    analyst, _ = make_roles(llm)
    tools = Tools(repo / 'sut')
    spec = analyst(tools)
    assert spec['output_level']['value'] == 'N1'
    assert tools.refused == 1 and tools.calls == 2  # the video was refused and the refusal went back as an error
    assert llm.usage['calls'] == 3


def test_programmer_writes_adapter_and_feedback_reaches_model(repo):
    client = FakeOpenAI(['done',  # claims done without writing: gets told to write
                         [('write_file', {'path': 'adapter.py', 'content': 'def vocabulary():\n    return []\n'})],
                         'done'])
    llm = LLM('openai', 'm', client=client)
    _, programmer = make_roles(llm)
    out = repo / 'out'
    programmer(Tools(repo / 'sut', output=out, role='programmer'), SPEC, {'ok': False, 'check': 'shape'})
    assert (out / 'adapter.py').exists()
    assert 'failed validation' in client.seen[0]['content']
    assert llm.usage['cost_known'] and llm.usage['cost_usd'] == pytest.approx(0.003)


def test_programmer_turn_limit_does_not_raise(repo):
    llm = LLM('openai', 'm', client=FakeOpenAI(['done'] * 3), max_turns=3)
    _, programmer = make_roles(llm)
    programmer(Tools(repo / 'sut', output=repo / 'out', role='programmer'), SPEC, None)
    assert not (repo / 'out' / 'adapter.py').exists()


def test_unknown_provider_and_missing_key(monkeypatch):
    with pytest.raises(ValueError):
        LLM('nope', 'm')
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    with pytest.raises(ValueError, match='OPENROUTER_API_KEY'):
        LLM('openrouter', 'm')
