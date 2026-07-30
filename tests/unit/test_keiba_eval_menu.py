from __future__ import annotations

import argparse

from scripts import keiba_eval_menu


def test_menu_has_supported_workflows() -> None:
    assert set(keiba_eval_menu.MENU) == {"1", "2", "3", "4", "5", "q"}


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
