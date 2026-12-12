"""A1-A2 loop: analyst -> InterfaceSpec -> programmer -> adapter -> validate_adapter, up to 3 attempts.

The roles are callables, so the same loop runs with a real LLM or with a scripted one in the tests:
  analyst(tools) -> dict (an InterfaceSpec)
  programmer(tools, spec, feedback) -> None (writes ADAPTER_NAME through tools.write_file)
feedback is the previous validation result, or None on the first attempt and in the no-feedback ablation.
A plain function instead of a graph framework: three steps and a counter need no orchestration layer.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from .contracts import InterfaceSpec
from .tools import Tools

ADAPTER_NAME = 'adapter.py'
PROMPTS = Path(__file__).with_name('prompts')


def prompts_hash():
    h = hashlib.sha256()
    for p in sorted(PROMPTS.glob('*.md')):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def run_agent(analyst, programmer, validate, sut_repo, output, blocked_roots=(), max_attempts=3, feedback=True,
              ask_human=None, approve_spec=None, log=None):
    """validate(adapter_path, spec) -> validate_adapter result. ask_human(questions) -> {field: answer} or None.

    Returns the record for agent_results.csv plus 'spec', 'adapter' (path or None) and 'diagnosis' on failure.
    """
    output = Path(output)
    rec = {'prompts_hash': prompts_hash(), 'ablation': 'with_feedback' if feedback else 'without_feedback',
           'human_interventions': [], 'failed_check': [], 'diagnosis': None}
    ro = Tools(sut_repo, blocked_roots=blocked_roots, log=log, role='analyst')
    t0 = time.time()
    spec = InterfaceSpec.model_validate(analyst(ro))
    gaps = spec.gaps()
    if gaps and ask_human:  # intervention 1: unknown fields become questions
        rec['human_interventions'].append('spec_gaps')
        for field, answer in (ask_human(gaps) or {}).items():
            setattr(spec, field, type(getattr(spec, field))(value=answer, evidence=['human']))
    if approve_spec:  # intervention 2 (optional)
        rec['human_interventions'].append('spec_approval')
        spec = InterfaceSpec.model_validate(approve_spec(spec) or spec)
    rec['analyst_time_s'] = time.time() - t0

    rw = Tools(sut_repo, output=output, blocked_roots=blocked_roots, log=log, role='programmer')
    t_prog = t_val = 0.0
    result = None
    for attempt in range(1, max_attempts + 1):
        t = time.time()
        programmer(rw, spec, result if (feedback and result) else None)
        t_prog += time.time() - t
        adapter = output / ADAPTER_NAME
        t = time.time()
        result = validate(adapter, spec) if adapter.exists() else \
            {'ok': False, 'check': 'shape', 'detail': f'{ADAPTER_NAME} was not written', 'repeatable': None}
        t_val += time.time() - t
        rec['failed_check'].append(result['check'])
        if result['ok']:
            break
    rec.update(attempts=attempt, approved=result['ok'], adapter_source='generated' if result['ok'] else 'manual',
               programmer_time_s=t_prog, validation_time_s=t_val, repeatable=result.get('repeatable'),
               refused_accesses=ro.refused + rw.refused, spec=spec, adapter=str(adapter) if result['ok'] else None)
    if not result['ok']:  # intervention 3: diagnosis, and the process continues with the manual adapter
        rec['human_interventions'].append('fallback_manual')
        rec['diagnosis'] = {'spec': spec.model_dump(), 'last_check': result['check'], 'last_error': result['detail']}
    return rec
