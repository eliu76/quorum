"""Shared pytest setup: exposes the synthetic FCS fixtures to tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
DATA_DIR = FIXTURES_DIR / "data"

# pytest runs with --import-mode=importlib, so make `make_fixtures` importable explicitly.
if str(FIXTURES_DIR) not in sys.path:
    sys.path.insert(0, str(FIXTURES_DIR))


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    """Directory holding the checked-in synthetic FCS files."""
    return DATA_DIR


@pytest.fixture(scope="session")
def fcs_paths() -> dict[str, Path]:
    """Map of fixture file name (e.g. ``basic_31.fcs``) to its absolute path."""
    return {p.name: p for p in sorted(DATA_DIR.glob("*.fcs"))}
