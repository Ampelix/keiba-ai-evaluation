from __future__ import annotations

import argparse

from scripts import keiba_eval_menu


def test_menu_has_supported_workflows() -> None:
    assert set(keiba_eval_menu.MENU) == {"1", "2", "3", "4", "5", "6", "q"}


def test_realdata_resume_command(monkeypatch) -> None:
    captured: list[list[str]] = []
    monkeypatch.setattr(keiba_eval_menu, "confirm", lambda _prompt, _assume_yes: True)
    monkeypatch.setattr(keiba_eval_menu, "run", lambda command: captured.append(command) or 0)
    args = argparse.Namespace(
        demo_config="demo.yaml",
        realdata_config="realdata.yaml",
        output_root="artifacts/eval",
        prediction_json=None,
        yes=False,
    )

    assert keiba_eval_menu.run_action("4", args) == 0
    assert captured[0][-1] == "--resume"


def test_weekend_view_command_uses_public_db_entrypoint(monkeypatch) -> None:
    captured: list[list[str]] = []
    monkeypatch.setattr(keiba_eval_menu, "confirm", lambda _prompt, _assume_yes: True)
    monkeypatch.setattr(keiba_eval_menu, "run", lambda command: captured.append(command) or 0)
    args = argparse.Namespace(
        weekend_date="2026-06-14",
        psql_url="postgresql://example",
        skip_win5=True,
        yes=True,
    )

    assert keiba_eval_menu.run_action("6", args) == 0
    assert captured[0][1:5] == ["scripts/run_public_weekend_view.py", "--date", "2026-06-14", "--yes"]
    assert "--psql-url" in captured[0]
    assert "--skip-win5" in captured[0]
