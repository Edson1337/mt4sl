"""Agent harness with a fake SUT and a scripted LLM (no GPU, no data, no API)."""
import json

import pytest
from pydantic import ValidationError

from mt4sl_agent.contracts import InterfaceSpec, Output
from mt4sl_agent.loop import ADAPTER_NAME, run_agent
from mt4sl_agent.tools import Refused, Tools
from mt4sl_agent.validation import validate_adapter

GLOSSES = ['APPLE', 'BOOK', 'CAT', 'DOG']

# fake SUT: a "video" (and its "keypoints") is a text file holding its gloss
GOOD = '''
VOCAB = %r
def _topk(g, shift=0):
    i = (VOCAB.index(g) + shift) %% len(VOCAB)
    return {"topk": [[VOCAB[i], 0.7], [VOCAB[(i + 1) %% 4], 0.2], [VOCAB[(i + 2) %% 4], 0.1]]}
def predict_video(p): return _topk(open(p).read().strip())
def predict_keypoints(p): return _topk(open(p).read().strip())
def normalize(k): return k
def vocabulary(): return VOCAB
def train_data(): return []
''' % GLOSSES
MUTANTS = {  # defect -> check that must catch it
    'shifted_vocabulary': (GOOD.replace('def predict_video(p): return _topk(open(p).read().strip())',
                                        'def predict_video(p): return _topk(open(p).read().strip(), 1)')
                           .replace('def predict_keypoints(p): return _topk(open(p).read().strip())',
                                    'def predict_keypoints(p): return _topk(open(p).read().strip(), 1)'), 'sanity'),
    'paths_disagree': (GOOD.replace('def predict_keypoints(p): return _topk(open(p).read().strip())',
                                    'def predict_keypoints(p): return _topk(open(p).read().strip(), 1)'), 'equivalence'),
    'no_normalize': (GOOD.replace('def normalize(k): return k\n', ''), 'shape'),
    'not_softmax': (GOOD.replace('0.7]', '7.0]'), 'shape'),
    'truncated_topk': (GOOD.replace(', [VOCAB[(i + 2) %% 4], 0.1]'.replace('%%', '%'), ''), 'shape'),
    'crashes': (GOOD.replace('def vocabulary(): return VOCAB', 'def vocabulary(): raise RuntimeError("boom")'), 'shape'),
}


def spec_dict(space='keypoints', gap=None):
    d = {k: {'value': 'x', 'evidence': ['train.py:1']} for k in InterfaceSpec.model_fields}
    d['input_space']['value'], d['output_level']['value'] = space, 'N1'
    if gap:
        d[gap] = {'unknown': True, 'justification': 'searched *.py for "weights"; not found'}
    return d


@pytest.fixture
def samples(tmp_path):
    out = []
    for i, g in enumerate(GLOSSES * 3):
        v, k = tmp_path / 'data' / f'v{i}.txt', tmp_path / 'data' / f'v{i}.kp'
        v.parent.mkdir(exist_ok=True)
        v.write_text(g)
        k.write_text(g)
        out.append((str(v), g, str(k)))
    return out


def _write(tmp_path, code, name='adapter.py'):
    p = tmp_path / name
    p.write_text(code)
    return p


# ------------------------------------------------------------------ contracts
def test_contracts():
    with pytest.raises(ValidationError):  # unknown without justification
        InterfaceSpec.model_validate({**spec_dict(), 'weights': {'unknown': True}})
    with pytest.raises(ValidationError):
        InterfaceSpec.model_validate(spec_dict(space='video'))
    s = InterfaceSpec.model_validate(spec_dict(gap='weights'))
    assert list(s.gaps()) == ['weights'] and 'predict_keypoints' in s.required_functions()
    assert 'predict_keypoints' not in InterfaceSpec.model_validate(spec_dict('pixels')).required_functions()
    Output(topk=[('A', 0.6), ('B', 0.3), ('C', 0.1)])
    for bad in ([('A', 0.6), ('B', 0.4)], [('A', 0.1), ('B', 0.6), ('C', 0.1)], [('A', 3.0), ('B', 1.0), ('C', 0.5)]):
        with pytest.raises(ValidationError):
            Output(topk=bad)


# ------------------------------------------------------------------ tools
def test_tools_constraints(tmp_path):
    repo, ref, out, log = tmp_path / 'sut', tmp_path / 'sut' / 'reference', tmp_path / 'out', tmp_path / 'log.jsonl'
    ref.mkdir(parents=True)
    (repo / 'model.py').write_text('import torch\nWEIGHTS = "w.pt"\n')
    (repo / 'w.pt').write_text('binary')
    (ref / 'sut_wrapper.py').write_text('secret')
    (tmp_path / 'outside.py').write_text('x')
    (repo / 'link.py').symlink_to(tmp_path / 'outside.py')
    t = Tools(repo, output=out, blocked_roots=[ref], max_calls=12, log=log, role='programmer')
    assert '2: WEIGHTS' in t.read_file('model.py')
    assert 'model.py:2' in t.search('WEIGHTS') and 'sut_wrapper' not in t.search('secret')
    for call in (lambda: t.read_file('../outside.py'), lambda: t.read_file('link.py'), lambda: t.read_file('w.pt'),
                 lambda: t.read_file('reference/sut_wrapper.py'), lambda: t.write_file('../escape.py', 'x'),
                 lambda: t.write_file('notes.txt', 'x')):
        with pytest.raises(Refused):
            call()
    assert t.write_file('adapter.py', 'x') and (out / 'adapter.py').exists()
    with pytest.raises(Refused, match='read-only|cannot write'):
        Tools(repo).write_file('adapter.py', 'x')
    while t.calls < 12:
        t.list_dir()
    with pytest.raises(Refused, match='limit'):
        t.list_dir()
    entries = [json.loads(s) for s in log.read_text().splitlines()]
    assert t.refused == 7 and sum(e['refused'] for e in entries) == 7 and all(e['role'] == 'programmer' for e in entries)


# ------------------------------------------------------------------ validation and mutants
def test_good_adapter_passes(tmp_path, samples):
    r = validate_adapter(_write(tmp_path, GOOD), InterfaceSpec.model_validate(spec_dict()), samples)
    assert r['ok'] and r['repeatable']


@pytest.mark.parametrize('mutant', MUTANTS)
def test_mutants_are_caught_by_the_expected_check(tmp_path, samples, mutant):
    code, check = MUTANTS[mutant]
    r = validate_adapter(_write(tmp_path, code), InterfaceSpec.model_validate(spec_dict()), samples)
    assert not r['ok'] and r['check'] == check, r


def test_pixel_sut_needs_no_keypoint_path(tmp_path, samples):
    code = MUTANTS['paths_disagree'][0].replace('def normalize(k): return k\n', '')
    assert validate_adapter(_write(tmp_path, code), InterfaceSpec.model_validate(spec_dict('pixels')), samples)['ok']


# ------------------------------------------------------------------ loop with a scripted LLM
def _run(tmp_path, samples, programmer_codes, gap=None, feedback=True, ask_human=None, seen=None, **kw):
    repo = tmp_path / 'sut'
    repo.mkdir(exist_ok=True)
    (repo / 'model.py').write_text('# SUT\n')
    codes = iter(programmer_codes)

    def analyst(tools):
        tools.read_file('model.py')
        return spec_dict(gap=gap)

    def programmer(tools, spec, fb):
        if seen is not None:
            seen.append(fb)
        tools.write_file(ADAPTER_NAME, next(codes))

    return run_agent(analyst, programmer, lambda a, s: validate_adapter(a, s, samples), repo, tmp_path / 'out',
                     feedback=feedback, ask_human=ask_human, log=tmp_path / 'log.jsonl', **kw)


def test_loop_good_first_attempt(tmp_path, samples):
    r = _run(tmp_path, samples, [GOOD])
    assert r['approved'] and r['attempts'] == 1 and r['adapter_source'] == 'generated' and not r['human_interventions']


def test_loop_spec_gap_becomes_a_question(tmp_path, samples):
    asked = []
    r = _run(tmp_path, samples, [GOOD], gap='weights', ask_human=lambda q: asked.append(q) or {'weights': 'ckpt.pt'})
    assert asked == [{'weights': 'searched *.py for "weights"; not found'}]
    assert r['spec'].weights.value == 'ckpt.pt' and r['human_interventions'] == ['spec_gaps']


def test_loop_fails_once_then_passes_with_feedback(tmp_path, samples):
    seen = []
    r = _run(tmp_path, samples, [MUTANTS['shifted_vocabulary'][0], GOOD], seen=seen)
    assert r['approved'] and r['attempts'] == 2 and r['failed_check'] == ['sanity', None]
    assert seen[0] is None and seen[1]['check'] == 'sanity' and 'top-1' in seen[1]['detail']


def test_loop_always_fails_falls_back_to_manual(tmp_path, samples):
    r = _run(tmp_path, samples, [MUTANTS['paths_disagree'][0]] * 3)
    assert not r['approved'] and r['attempts'] == 3 and r['adapter_source'] == 'manual' and r['adapter'] is None
    assert r['diagnosis']['last_check'] == 'equivalence' and r['human_interventions'] == ['fallback_manual']


def test_ablation_without_feedback(tmp_path, samples):
    seen = []
    r = _run(tmp_path, samples, [MUTANTS['not_softmax'][0]] * 3, feedback=False, seen=seen)
    assert seen == [None, None, None] and r['ablation'] == 'without_feedback' and not r['approved']


def test_pipeline_node_gets_generated_or_manual_adapter(tmp_path, samples):
    got = []
    pipe = lambda spec, adapter: got.append(str(adapter)) or 'report'  # noqa: E731
    r = _run(tmp_path, samples, [GOOD], pipeline=pipe, manual_adapter='manual.py')
    assert r['report'] == 'report' and got[-1].endswith('out/adapter.py')
    r = _run(tmp_path, samples, [MUTANTS['crashes'][0]] * 3, pipeline=pipe, manual_adapter='manual.py')
    assert r['adapter_source'] == 'manual' and got[-1] == 'manual.py'
    assert _run(tmp_path, samples, [MUTANTS['crashes'][0]] * 3, pipeline=pipe)['report'] is None


def test_reference_adapters_shape_and_metadata(tmp_path, monkeypatch):
    """The manual ASL Citizen adapters import, expose the contract and read the class index (no torch needed)."""
    import ast
    from pathlib import Path

    from mt4sl_agent.validation import call
    root = Path(__file__).resolve().parents[1] / 'adapters'
    csv = tmp_path / 'train.csv'
    rows = ''.join(f'P{i % 7},v{i}.mp4,G{i:04d},x\n' for i in range(2731))  # the wrapper checks the 2731 classes
    csv.write_text('Participant ID,Video file,Gloss,ASL-LEX Code\n' + rows)
    monkeypatch.setenv('ASL_CITIZEN_TRAIN', str(csv))
    for name, space in (('asl_citizen_stgcn.py', 'keypoints'), ('asl_citizen_i3d.py', 'pixels')):
        tree = ast.parse((root / name).read_text())
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        names |= {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
        assert set(InterfaceSpec.model_validate(spec_dict(space)).required_functions()) <= names
        vocab = call(root / name, 'vocabulary')
        assert len(vocab) == 2731 and vocab[:2] == ['G0000', 'G0001']
        assert call(root / name, 'train_data')[1] == {'video': 'v1.mp4', 'gloss_or_sequence': 'G0001', 'signer': 'P1'}
