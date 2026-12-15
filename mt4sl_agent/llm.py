"""LLM backends and the two LLM-backed roles (analyst, programmer) for run_agent.

Providers (AGENT_PROVIDER):
- openrouter, openai, gemini, ollama, vllm: OpenAI-compatible Chat Completions (`openai` SDK);
- anthropic: native Messages API (`anthropic` SDK).
Credentials and model come from the environment or a `.env` file (see `.env.example`); keys are never logged.
Each role is a manual tool-calling loop over the constrained `Tools`: every call still goes through the
JSONL log and the refusal rules, whatever the provider.
"""
import json
import os
import re
from pathlib import Path

from .contracts import InterfaceSpec

PROMPTS = Path(__file__).parent / 'prompts'

# provider -> (backend, default base URL, API key variable)
PROVIDERS = {
    'openrouter': ('openai', 'https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY'),
    'openai': ('openai', None, 'OPENAI_API_KEY'),
    'gemini': ('openai', 'https://generativelanguage.googleapis.com/v1beta/openai/', 'GEMINI_API_KEY'),
    'ollama': ('openai', 'http://localhost:11434/v1', None),
    'vllm': ('openai', 'http://localhost:8000/v1', None),
    'anthropic': ('anthropic', None, 'ANTHROPIC_API_KEY'),
}

# Claude models that accept server-side refusal fallbacks (fallbacks="default")
FALLBACK_MODELS = {'claude-fable-5-2', 'claude-fable-5-1', 'claude-opus-5-5', 'claude-opus-5', 'claude-sonnet-5-5'}

TOOL_SPECS = {
    'list_dir': ('List a directory of the SUT repository (relative path).',
                 {'path': {'type': 'string'}}, ['path']),
    'read_file': ('Read a text file of the SUT repository, with line numbers; optional 1-based line range.',
                  {'path': {'type': 'string'}, 'start': {'type': 'integer'}, 'end': {'type': 'integer'}}, ['path']),
    'search': ('Regex search over the SUT repository; returns path:line: text.',
               {'pattern': {'type': 'string'}}, ['pattern']),
    'write_file': ('Write a .py file in the output folder (whole content).',
                   {'path': {'type': 'string'}, 'content': {'type': 'string'}}, ['path', 'content']),
}


def load_env(path='.env'):
    """Minimal .env loader: KEY=VALUE lines; never overrides variables already set (e.g. Colab Secrets)."""
    p = Path(path)
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLM:
    """One provider + model. `usage` accumulates calls, tokens and (when the provider reports it) cost in USD."""

    def __init__(self, provider=None, model=None, base_url=None, max_turns=None, client=None):
        self.provider = provider or os.environ.get('AGENT_PROVIDER', 'openrouter')
        if self.provider not in PROVIDERS:
            raise ValueError(f'unknown provider {self.provider!r}; choose one of {sorted(PROVIDERS)}')
        self.backend, default_url, key_var = PROVIDERS[self.provider]
        self.model = model or os.environ.get('AGENT_MODEL')
        if not self.model:
            raise ValueError('set AGENT_MODEL (e.g. in .env)')
        self.max_turns = int(max_turns or os.environ.get('AGENT_MAX_TURNS', 40))
        self.effort = os.environ.get('AGENT_EFFORT') or None
        self.usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'cost_usd': 0.0, 'cost_known': True}
        if client is not None:
            self.client = client
        elif self.backend == 'anthropic':
            import anthropic  # resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile
            self.client = anthropic.Anthropic()
        else:
            from openai import OpenAI
            key = os.environ.get(key_var) if key_var else 'local'
            if not key:
                raise ValueError(f'set {key_var} (e.g. in .env)')
            self.client = OpenAI(api_key=key, base_url=base_url or os.environ.get('AGENT_BASE_URL') or default_url)

    def _count(self, inp, out, cost):
        self.usage['calls'] += 1
        self.usage['input_tokens'] += inp or 0
        self.usage['output_tokens'] += out or 0
        if cost is None:
            self.usage['cost_known'] = False
        else:
            self.usage['cost_usd'] += float(cost)

    def run(self, system, user, tools, names, check=None):
        """Tool loop until the model answers without tool calls. `check(text)` returns an error message to send
        back (the model gets another turn) or None to accept. Returns the accepted final text."""
        execute = _executor(tools)
        loop = self._run_anthropic if self.backend == 'anthropic' else self._run_openai
        return loop(system, user, names, execute, check or (lambda text: None))

    # --------------------------------------------------------------- OpenAI-compatible
    def _run_openai(self, system, user, names, execute, check):
        specs = [{'type': 'function', 'function': {'name': n, 'description': TOOL_SPECS[n][0], 'parameters': {
            'type': 'object', 'properties': TOOL_SPECS[n][1], 'required': TOOL_SPECS[n][2]}}} for n in names]
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
        extra = {'usage': {'include': True}} if self.provider == 'openrouter' else None
        for _ in range(self.max_turns):
            r = self.client.chat.completions.create(model=self.model, messages=msgs, tools=specs, extra_body=extra)
            u = r.usage
            cost = getattr(u, 'cost', None) if u else None
            if cost is None and u is not None and getattr(u, 'model_extra', None):
                cost = u.model_extra.get('cost')
            self._count(getattr(u, 'prompt_tokens', 0), getattr(u, 'completion_tokens', 0), cost)
            m = r.choices[0].message
            calls = m.tool_calls or []
            msgs.append({'role': 'assistant', 'content': m.content or '', **({'tool_calls': [
                {'id': c.id, 'type': 'function', 'function': {'name': c.function.name,
                                                              'arguments': c.function.arguments}} for c in calls]}
                                                                               if calls else {})})
            if calls:
                for c in calls:
                    msgs.append({'role': 'tool', 'tool_call_id': c.id,
                                 'content': execute(c.function.name, c.function.arguments)[0]})
                continue
            error = check(m.content or '')
            if error is None:
                return m.content or ''
            msgs.append({'role': 'user', 'content': error})
        raise RuntimeError(f'turn limit reached ({self.max_turns})')

    # --------------------------------------------------------------- Anthropic Messages API
    def _run_anthropic(self, system, user, names, execute, check):
        specs = [{'name': n, 'description': TOOL_SPECS[n][0], 'input_schema': {
            'type': 'object', 'properties': TOOL_SPECS[n][1], 'required': TOOL_SPECS[n][2]}} for n in names]
        msgs = [{'role': 'user', 'content': user}]
        kw = {'output_config': {'effort': self.effort}} if self.effort else {}
        create = self.client.messages.create
        if self.model in FALLBACK_MODELS:  # policy declines are re-run server-side instead of ending the run
            create = self.client.beta.messages.create
            kw.update(betas=['server-side-fallback-2026-07-01'], fallbacks='default')
        for _ in range(self.max_turns):
            r = create(model=self.model, max_tokens=16000, system=system, tools=specs,
                                            messages=msgs, cache_control={'type': 'ephemeral'}, **kw)
            self._count(r.usage.input_tokens + (getattr(r.usage, 'cache_read_input_tokens', 0) or 0)
                        + (getattr(r.usage, 'cache_creation_input_tokens', 0) or 0), r.usage.output_tokens, None)
            if r.stop_reason == 'refusal':
                raise RuntimeError(f'model refused: {getattr(r, "stop_details", None)}')
            msgs.append({'role': 'assistant', 'content': r.content})  # whole content, thinking blocks included
            uses = [b for b in r.content if b.type == 'tool_use']
            if uses:
                results = []
                for b in uses:
                    out, err = execute(b.name, b.input)
                    results.append({'type': 'tool_result', 'tool_use_id': b.id, 'content': out, 'is_error': err})
                msgs.append({'role': 'user', 'content': results})  # all results in one message
                continue
            text = ''.join(b.text for b in r.content if b.type == 'text')
            error = check(text)
            if error is None:
                return text
            msgs.append({'role': 'user', 'content': error})
        raise RuntimeError(f'turn limit reached ({self.max_turns})')


def _executor(tools):
    def execute(name, args):
        """Run one tool call; refusals and bad arguments go back to the model as errors, never raise."""
        try:
            a = json.loads(args) if isinstance(args, str) else dict(args or {})
            if name not in TOOL_SPECS:
                raise ValueError(f'unknown tool {name}')
            return str(getattr(tools, name)(**a)), False
        except Exception as e:  # Refused, TypeError, JSON errors, missing files
            return f'ERROR: {type(e).__name__}: {e}', True
    return execute


def _json_object(text):
    """The JSON object in a reply (tolerates ```json fences and text around it)."""
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        raise ValueError('no JSON object in the reply')
    return json.loads(m.group(0))


def make_roles(llm, adapter_name='adapter.py'):
    """analyst(tools) -> dict and programmer(tools, spec, feedback) -> None, as run_agent expects."""
    analyst_prompt = (PROMPTS / 'analyst.md').read_text()
    programmer_prompt = (PROMPTS / 'programmer.md').read_text()
    result = {}

    def check_spec(text):
        try:
            result['spec'] = InterfaceSpec.model_validate(_json_object(text)).model_dump()
            return None
        except Exception as e:
            return f'Your reply is not a valid InterfaceSpec ({type(e).__name__}: {str(e)[:1500]}). ' \
                   'Reply again with only the corrected JSON object.'

    def analyst(tools):
        llm.run(analyst_prompt, 'The SUT repository root is ".". Explore it with the tools, then reply with only '
                                'the InterfaceSpec JSON object.', tools, ['list_dir', 'read_file', 'search'],
                check_spec)
        return result['spec']

    def programmer(tools, spec, feedback):
        target = Path(tools.output) / adapter_name
        user = f'InterfaceSpec:\n{json.dumps(spec.model_dump() if hasattr(spec, "model_dump") else spec, indent=1)}'
        if feedback:
            user += f'\n\nThe previous adapter failed validation:\n{json.dumps(feedback, default=str)[:4000]}'
        user += f'\n\nWrite the whole module with write_file("{adapter_name}", ...), then reply "done".'
        before = target.stat().st_mtime_ns if target.exists() else None  # a retry must write a new version

        def written(text):
            return None if target.exists() and target.stat().st_mtime_ns != before else \
                f'You have not written {adapter_name} yet.'
        try:
            llm.run(programmer_prompt, user, tools, ['list_dir', 'read_file', 'search', 'write_file'], written)
        except RuntimeError:
            pass  # turn limit or refusal: validation then fails on the missing or partial adapter

    return analyst, programmer
