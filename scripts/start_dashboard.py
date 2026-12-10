#!/usr/bin/env python3
"""Standalone launcher for the Prime-RL Dashboard.

Works in lightweight Python environments (e.g. an SGLang/vLLM container or a
minimal venv with FastAPI + Uvicorn + orjson) without requiring the full
Prime-RL / verifiers / wandb dependency tree.

Example:
    python scripts/start_dashboard.py --runs-dir /path/to/runs --port 7788
"""

import argparse
import importlib.abc
import importlib.machinery
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _install_optional_stubs(runs_dir: Path) -> None:
    """Stub optional Prime-RL config/wandb imports when running standalone."""
    prefixes = (
        "verifiers",
        "prime_rl.configs",
        "prime_rl.utils.config",
        "wandb",
        "prime_runs",
        "wandb_workspaces",
        "wandb_gql",
    )

    class _StubMod(types.ModuleType):
        def __init__(self, name: str):
            super().__init__(name)
            self.__path__ = []

        def __getattr__(self, name: str):
            if name == "default_output_dir":
                return lambda: runs_dir
            if name == "EXCLUDE_FIELDS":
                return {"nodes": {"__all__": set()}}
            return type(name, (), {})

    class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if any(fullname == p or fullname.startswith(p + ".") for p in prefixes):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            return _StubMod(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _StubFinder())


def main() -> None:
    p = argparse.ArgumentParser(description="Start the standalone Prime-RL Dashboard server.")
    p.add_argument("--runs-dir", required=True, help="Directory containing RL run folders (metrics.jsonl / traces.jsonl).")
    p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=7788, help="Bind port (default: 7788).")
    p.add_argument("--no-isolated", action="store_true", help="Allow scanning extra default output directories.")
    p.add_argument("--read-only", action="store_true", help="Disable editing/saving dashboard threshold & guide overrides.")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir).expanduser().resolve()
    _install_optional_stubs(runs_dir)

    import uvicorn
    from prime_rl.dashboard import server

    server.output_dirs = [runs_dir]
    server.isolated = not args.no_isolated
    server.read_only = args.read_only
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
