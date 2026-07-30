from __future__ import annotations


def build_oof_predictions(*args, **kwargs):
    from .walk_forward import build_oof_predictions as _build_oof_predictions

    return _build_oof_predictions(*args, **kwargs)


def run_backtest(*args, **kwargs):
    from .walk_forward import run_backtest as _run_backtest

    return _run_backtest(*args, **kwargs)


__all__ = ["build_oof_predictions", "run_backtest"]
