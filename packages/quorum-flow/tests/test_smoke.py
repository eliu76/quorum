"""Scaffold smoke tests: packages import, versions match, core stays independent."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

PACKAGES = ["quorum_core", "quorum_flow", "quorum_spike"]
REPO = Path(__file__).resolve().parents[3]
CORE = REPO / "packages" / "quorum-core"


def test_packages_import() -> None:
    for name in PACKAGES:
        module = importlib.import_module(name)
        assert module.__version__ == "0.0.1", name


def test_quorum_core_pulls_in_no_gpl_stack() -> None:
    # Fresh interpreter: importing quorum_core alone must not load these modules.
    code = (
        "import sys, quorum_core; "
        "bad = [m for m in ('flowsom', 'diptest', 'rpy2', 'quorum_flow', 'quorum_spike') "
        "if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_quorum_core_declares_no_dependencies() -> None:
    meta = tomllib.loads((CORE / "pyproject.toml").read_text())
    assert meta["project"].get("dependencies", []) == []


@pytest.mark.parametrize("forbidden", ["quorum_flow", "quorum_spike"])
def test_quorum_core_imports_nothing_from_flow_or_spike(forbidden: str) -> None:
    for path in (CORE / "src" / "quorum_core").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(n.split(".")[0] == forbidden for n in names), path
