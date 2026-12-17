"""Shared pytest setup for the spike tests: exposes the quorum-flow synthetic FCS fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

_FLOW_FIXTURES = (
    Path(__file__).resolve().parents[2] / "packages" / "quorum-flow" / "tests" / "fixtures" / "data"
)


@pytest.fixture(scope="session")
def flow_fixture_dir() -> Path:
    """Directory holding the checked-in synthetic FCS files of quorum-flow."""
    return _FLOW_FIXTURES
