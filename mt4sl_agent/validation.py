"""validate_adapter: deterministic checks of a generated adapter, in order, stopping at the first failure.

1. shape: the module imports, the functions required by input_space exist, outputs are valid, vocabulary not empty;
2. accuracy sanity: top-1 >= 80% on train videos (catches defects hitting both paths, e.g. a shifted vocabulary);
3. injection equivalence (keypoint SUTs): predict_video(v) and predict_keypoints(keypoints of v) give the same top-1;
4. repeatability: the same video twice gives the same output (logged, never a failure: MR0 measures it again).
The failed check and its detail are the feedback for the programmer.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError

from .contracts import InterfaceSpec, Output

RUNNER = Path(__file__).with_name('run_adapter.py')


class AdapterError(Exception):
    pass


def call(adapter, func, *args, python=sys.executable, timeout=600):
    """Run adapter.func(*args) in a subprocess with a time limit; a SUT crash never brings the harness down."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'out.json'
        try:
            r = subprocess.run([python, str(RUNNER), str(adapter), func, *map(str, args), str(out)],
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise AdapterError(f'{func} exceeded {timeout} s')
        if r.returncode:
            raise AdapterError(f'{func} failed:\n{r.stderr[-2000:]}')
        return json.loads(out.read_text())


def _output(adapter, func, arg, **kw):
    raw = call(adapter, func, arg, **kw)
    try:
        return Output.model_validate(raw)
    except ValidationError as e:
        raise AdapterError(f'{func}({Path(arg).name}) returned an invalid Output: {e.errors()[0]["msg"]}')


def validate_adapter(adapter, spec: InterfaceSpec, samples, min_accuracy=0.8, n_sanity=10, n_equivalence=5, **kw):
    """samples: [(video, gloss, keypoints_npz)] from the train split, provided by the harness (never by the agent).

    Returns {'ok', 'check', 'detail', 'repeatable'}; 'check' is the failed check (or None).
    """
    def fail(check, detail):
        return {'ok': False, 'check': check, 'detail': detail, 'repeatable': None}

    try:  # 1. shape
        tree = ast.parse(Path(adapter).read_text())
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}  # defined, imported or assigned
        defined |= {a.asname or a.name for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        defined |= {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        missing = [f for f in spec.required_functions() if f not in defined]
        if missing:
            return fail('shape', f'missing functions for input_space={spec.input_space.value}: {missing}')
        vocab = call(adapter, 'vocabulary', **kw)
        if not vocab:
            return fail('shape', 'vocabulary() is empty')
        outs = {v: _output(adapter, 'predict_video', v, **kw) for v, _, _ in samples[:n_sanity]}
    except (SyntaxError, AdapterError) as e:
        return fail('shape', str(e))

    hits = sum(outs[v].topk[0][0] == g for v, g, _ in samples[:n_sanity])  # 2. accuracy sanity
    if hits < min_accuracy * len(outs):
        wrong = [(Path(v).name, g, outs[v].topk[0][0]) for v, g, _ in samples[:n_sanity] if outs[v].topk[0][0] != g]
        return fail('sanity', f'top-1 {hits}/{len(outs)} on train videos (need {min_accuracy:.0%}); '
                              f'(video, expected, predicted): {wrong[:5]}')

    if spec.input_space.value == 'keypoints':  # 3. injection equivalence
        try:
            diff = []
            for v, _, k in samples[:n_equivalence]:
                a, b = outs[v].topk[0][0], _output(adapter, 'predict_keypoints', k, **kw).topk[0][0]
                if a != b:
                    diff.append((Path(v).name, a, b))
        except AdapterError as e:
            return fail('equivalence', str(e))
        if diff:
            return fail('equivalence', f'video and keypoint paths disagree (video, via video, via keypoints): {diff}')

    v0 = samples[0][0]  # 4. repeatability (logged only)
    try:
        repeatable = _output(adapter, 'predict_video', v0, **kw).topk == outs[v0].topk
    except AdapterError:
        repeatable = False
    return {'ok': True, 'check': None, 'detail': '', 'repeatable': repeatable}
