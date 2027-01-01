"""Shared fixtures.

Every test runs with its own ``NEME_STATE_DIR``. The CLI now writes to the UI's
project registry (``<state dir>/db.sqlite``), so without this a test that calls
``project create`` would add junk projects to the developer's real list.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_state_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch,
) -> Path:
    state = tmp_path_factory.mktemp("neme-state")
    monkeypatch.setenv("NEME_STATE_DIR", str(state))
    # CLI tests stub run_extract in this process; a child process would not see the stub.
    monkeypatch.setenv("NEME_SUPERVISE", "0")
    return state
