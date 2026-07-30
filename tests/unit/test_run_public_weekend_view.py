from __future__ import annotations

import sys

from scripts import run_public_weekend_view


def test_public_weekend_runner_never_enables_external_refresh(monkeypatch) -> None:
    captured: list[object] = []

    class Completed:
        returncode = 0

    monkeypatch.setattr(sys, "argv", ["run_public_weekend_view.py", "--date", "2026-06-14", "--yes", "--skip-win5"])
    monkeypatch.setattr(run_public_weekend_view.subprocess, "run", lambda command, **_kwargs: captured.append(command) or Completed())

    assert run_public_weekend_view.main() == 0
    command = captured[0]
    assert isinstance(command, list)
    assert "--skip-netkeiba-refresh" in command
    assert "--skip-win5" in command
