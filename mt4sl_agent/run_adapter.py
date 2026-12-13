"""Runs one adapter function in its own process (the SUT environment): python run_adapter.py ADAPTER FUNC [ARG] OUT.

Only the standard library here, so it works in any SUT environment. The result goes to OUT as JSON.
"""
import importlib.util
import json
import os
import sys


def main(adapter, func, *rest):
    *arg, out = rest
    sys.path.insert(0, os.path.dirname(os.path.abspath(adapter)))  # helpers next to the adapter
    spec = importlib.util.spec_from_file_location('adapter', adapter)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = getattr(mod, func)(*arg)
    with open(out, 'w') as f:
        json.dump(res, f, default=str)


if __name__ == '__main__':
    main(*sys.argv[1:])
