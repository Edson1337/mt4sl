"""Tools of the agent harness, with the constraints enforced in code (not only in the prompt).

Read tools work only inside the SUT repository; write_file only inside the output folder. Media and data files are
refused, and so is the MT4SL repository (it holds the reference adapter, sut_wrapper.py). Every call, refused or not,
goes to a JSONL log, so constraint compliance can be audited.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

BLOCKED_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.npz', '.npy', '.pkl', '.pt', '.pth', '.ckpt',
                      '.bin', '.safetensors', '.h5', '.onnx', '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.zip', '.tar', '.gz'}
MAX_READ_BYTES = 200_000


class Refused(Exception):
    """A tool call the constraints do not allow. The message goes back to the LLM."""


class Tools:
    def __init__(self, repo, output=None, blocked_roots=(), max_calls=200, log=None, role='analyst'):
        self.repo = Path(repo).resolve()
        self.output = Path(output).resolve() if output else None
        self.blocked = [Path(b).resolve() for b in blocked_roots]
        self.max_calls, self.calls, self.refused = max_calls, 0, 0
        self.log, self.role = (Path(log) if log else None), role

    # ---------------------------------------------------------------- constraints
    def _check(self, path, root, write=False):
        p = (root / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()  # resolve() follows symlinks
        if not p.is_relative_to(root):
            raise Refused(f'outside the allowed root: {path}')
        if any(p.is_relative_to(b) for b in self.blocked):
            raise Refused(f'blocked location: {path}')
        if p.suffix.lower() in BLOCKED_EXTENSIONS:
            raise Refused(f'media or data files are not readable by agents: {path}')
        if write and p.suffix != '.py':
            raise Refused('only .py files can be written')
        return p

    def _call(self, tool, args, fn):
        self.calls += 1
        entry = {'t': time.time(), 'role': self.role, 'tool': tool, 'args': args}
        try:
            if self.calls > self.max_calls:
                raise Refused(f'call limit reached ({self.max_calls})')
            out = fn()
            entry.update(refused=False, size=len(out))
            return out
        except Refused as e:
            self.refused += 1
            entry.update(refused=True, reason=str(e))
            raise
        finally:
            if self.log:
                self.log.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log, 'a') as f:
                    f.write(json.dumps(entry) + '\n')

    # ---------------------------------------------------------------- tools
    def list_dir(self, path='.'):
        def run():
            p = self._check(path, self.repo)
            return '\n'.join(sorted(c.name + ('/' if c.is_dir() else '') for c in p.iterdir()))
        return self._call('list_dir', {'path': str(path)}, run)

    def read_file(self, path, start=1, end=None):
        def run():
            p = self._check(path, self.repo)
            lines = p.read_text(errors='replace')[:MAX_READ_BYTES].splitlines()
            return '\n'.join(f'{i}: {s}' for i, s in enumerate(lines[start - 1:end], start))
        return self._call('read_file', {'path': str(path), 'start': start, 'end': end}, run)

    def search(self, pattern, max_hits=100):
        def run():
            rx, hits = re.compile(pattern), []
            for p in sorted(self.repo.rglob('*')):
                if len(hits) >= max_hits:
                    break
                try:
                    p = self._check(p, self.repo)
                except Refused:
                    continue  # skipped silently: listing blocked files would leak nothing, but reading them is refused
                if p.is_file():
                    for i, s in enumerate(p.read_text(errors='replace').splitlines(), 1):
                        if rx.search(s):
                            hits.append(f'{p.relative_to(self.repo)}:{i}: {s.strip()[:200]}')
            return '\n'.join(hits[:max_hits])
        return self._call('search', {'pattern': pattern}, run)

    def write_file(self, path, content):
        def run():
            if self.output is None:
                raise Refused('this role cannot write')
            p = self._check(path, self.output, write=True)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
            return f'wrote {p.name}'
        return self._call('write_file', {'path': str(path), 'size': len(content)}, run)
