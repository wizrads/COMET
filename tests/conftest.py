"""Keep tests out of the user's real ~/.ct_viewer (recent files, MC config)."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
