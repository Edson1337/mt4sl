"""A1-A2 loop: analyst -> InterfaceSpec -> programmer -> adapter -> validate_adapter, up to 3 attempts.

The roles are callables, so the same loop runs with a real LLM or with a scripted one in the tests:
  analyst(tools) -> dict (an InterfaceSpec)
  programmer(tools, spec, feedback) -> None (writes ADAPTER_NAME through tools.write_file)
feedback is the previous validation result, or None on the first attempt and in the no-feedback ablation.
LangGraph graph: analyst -> programmer -> validate -> (programmer again | pipeline | END). The optional last node
runs the deterministic test harness (A3-A8) with the approved adapter, or the manual one after the third failure, so
the graph executes the whole MT4SL process while the LLM only decides in A1-A2. No checkpointer: the loop takes
minutes and restarts from scratch; human questions and approval are callbacks inside the analyst node.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .contracts import InterfaceSpec
from .tools import Tools

ADAPTER_NAME = 'adapter.py'
PROMPTS = Path(__file__).with_name('prompts')


def prompts_hash():
    h = hashlib.sha256()
    for p in sorted(PROMPTS.glob('*.md')):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


class State(TypedDict, total=False):
    spec: Any
    result: Any
    attempt: int
    report: Any


def run_agent(analyst, programmer, validate, sut_repo, output, blocked_roots=(), max_attempts=3, feedback=True,
              ask_human=None, approve_spec=None, log=None, pipeline=None, manual_adapter=None):
    """validate(adapter_path, spec) -> validate_adapter result. ask_human(questions) -> {field: answer} or None.
    pipeline(spec, adapter_path) -> report (e.g. mt4sl_val.pipeline.run_pipeline bound to a config); it gets the
    generated adapter when approved, otherwise manual_adapter (skipped if there is none).

    Returns the record for agent_results.csv plus 'spec', 'adapter' (path or None) and 'diagnosis' on failure.
    """
    output = Path(output)
    adapter = output / ADAPTER_NAME
    rec = {'prompts_hash': prompts_hash(), 'ablation': 'with_feedback' if feedback else 'without_feedback',
           'human_interventions': [], 'failed_check': [], 'diagnosis': None,
           'analyst_time_s': 0.0, 'programmer_time_s': 0.0, 'validation_time_s': 0.0}
    ro = Tools(sut_repo, blocked_roots=blocked_roots, log=log, role='analyst')
    rw = Tools(sut_repo, output=output, blocked_roots=blocked_roots, log=log, role='programmer')

    def analyst_node(state):
        t = time.time()
        spec = InterfaceSpec.model_validate(analyst(ro))
        gaps = spec.gaps()
        if gaps and ask_human:  # intervention 1: unknown fields become questions
            rec['human_interventions'].append('spec_gaps')
            for field, answer in (ask_human(gaps) or {}).items():
                setattr(spec, field, type(getattr(spec, field))(value=answer, evidence=['human']))
        if approve_spec:  # intervention 2 (optional)
            rec['human_interventions'].append('spec_approval')
            spec = InterfaceSpec.model_validate(approve_spec(spec) or spec)
        rec['analyst_time_s'] += time.time() - t
        return {'spec': spec, 'attempt': 0, 'result': None}

    def programmer_node(state):
        t = time.time()
        programmer(rw, state['spec'], state['result'] if feedback else None)
        rec['programmer_time_s'] += time.time() - t
        return {'attempt': state['attempt'] + 1}

    def validate_node(state):
        t = time.time()
        result = validate(adapter, state['spec']) if adapter.exists() else \
            {'ok': False, 'check': 'shape', 'detail': f'{ADAPTER_NAME} was not written', 'repeatable': None}
        rec['validation_time_s'] += time.time() - t
        rec['failed_check'].append(result['check'])
        return {'result': result}

    def pipeline_node(state):
        chosen = adapter if state['result']['ok'] else manual_adapter
        return {'report': pipeline(state['spec'], chosen) if chosen else None}

    def retry(state):
        if not state['result']['ok'] and state['attempt'] < max_attempts:
            return 'programmer'
        return 'pipeline' if pipeline else END

    g = StateGraph(State)
    g.add_node('analyst', analyst_node)
    g.add_node('programmer', programmer_node)
    g.add_node('validate', validate_node)
    g.add_edge(START, 'analyst')
    g.add_edge('analyst', 'programmer')
    g.add_edge('programmer', 'validate')
    g.add_node('pipeline', pipeline_node)
    g.add_conditional_edges('validate', retry, ['programmer', 'pipeline', END])
    g.add_edge('pipeline', END)
    final = g.compile().invoke({})

    result, spec = final['result'], final['spec']
    rec.update(attempts=final['attempt'], approved=result['ok'], adapter_source='generated' if result['ok'] else 'manual',
               repeatable=result.get('repeatable'), refused_accesses=ro.refused + rw.refused, spec=spec,
               adapter=str(adapter) if result['ok'] else None, report=final.get('report'))
    if not result['ok']:  # intervention 3: diagnosis, and the process continues with the manual adapter
        rec['human_interventions'].append('fallback_manual')
        rec['diagnosis'] = {'spec': spec.model_dump(), 'last_check': result['check'], 'last_error': result['detail']}
    return rec
