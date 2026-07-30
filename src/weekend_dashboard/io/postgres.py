from __future__ import annotations

from sqlalchemy import create_engine


def make_engine(psql_url: str):
    return create_engine(psql_url, future=True)
