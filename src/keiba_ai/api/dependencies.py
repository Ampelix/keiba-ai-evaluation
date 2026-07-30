from __future__ import annotations

from fastapi import Request

from keiba_ai.config import AppConfig, load_config
from keiba_ai.data.repository import DataRepository


def get_config(request: Request) -> AppConfig:
    config = getattr(request.app.state, "config", None)
    if config is None:
        config = load_config("configs/demo.yaml")
        request.app.state.config = config
    return config


def get_repository(request: Request) -> DataRepository:
    repository = getattr(request.app.state, "repository", None)
    if repository is None:
        config = get_config(request)
        repository = DataRepository.from_dir(str(config.paths.data_dir))
        request.app.state.repository = repository
    return repository

