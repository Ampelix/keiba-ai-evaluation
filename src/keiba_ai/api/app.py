from __future__ import annotations

from fastapi import FastAPI

from keiba_ai.api.routes import router
from keiba_ai.config import load_config
from keiba_ai.data.repository import DataRepository


def create_app(config_path: str = "configs/demo.yaml") -> FastAPI:
    app = FastAPI(title="keiba-ai", version="0.1.0")
    app.state.config = load_config(config_path)
    app.state.repository = DataRepository.from_dir(str(app.state.config.paths.data_dir))
    app.include_router(router)
    return app

