from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from keiba_intuition.cli.export_db import main as export_db_main
from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.training.tasks import build_preference_tasks
from keiba_intuition.workers.run_jobs import run_once


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


class AgentToolGateway:
    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.read_roots = [
            self.workspace_root / "artifacts" / "intuition",
            self.workspace_root / "configs",
            self.workspace_root / "docs" / "intuition",
            self.workspace_root / "src" / "keiba_intuition",
        ]
        self.write_roots = [
            self.workspace_root / "artifacts" / "intuition",
            self.workspace_root / "configs",
            self.workspace_root / "docs" / "intuition",
        ]

    def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="read_workspace_text",
                description="Read a UTF-8 text file from allowed keiba_intuition paths.",
                input_schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            ),
            ToolSpec(
                name="write_workspace_text",
                description="Write UTF-8 text into allowed non-code paths such as artifacts/intuition or selected configs.",
                input_schema={
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            ),
            ToolSpec(
                name="query_intuition_db",
                description="Run read-only SELECT queries against the intuition database.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "db_path": {"type": "string"},
                        "sql": {"type": "string"},
                    },
                    "required": ["db_path", "sql"],
                },
            ),
            ToolSpec(
                name="enqueue_intuition_job",
                description="Insert a safe job into the keiba_intuition jobs table.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "db_path": {"type": "string"},
                        "job_type": {"type": "string"},
                        "target_type": {"type": "string"},
                        "target_id": {"type": "string"},
                        "payload": {"type": "object"},
                    },
                    "required": ["db_path", "job_type", "target_type", "target_id", "payload"],
                },
            ),
            ToolSpec(
                name="run_intuition_worker_once",
                description="Run one pending intuition job.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "db_path": {"type": "string"},
                        "llm_config": {"type": "string"},
                        "crawler_policy": {"type": "string"},
                        "source_config": {"type": "string"},
                        "artifact_root": {"type": "string"},
                    },
                    "required": ["db_path", "llm_config", "crawler_policy", "source_config", "artifact_root"],
                },
            ),
            ToolSpec(
                name="make_preference_tasks",
                description="Build human comparison tasks for one race.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "db_path": {"type": "string"},
                        "race_id": {"type": "string"},
                        "artifact_root": {"type": "string"},
                    },
                    "required": ["db_path", "race_id", "artifact_root"],
                },
            ),
            ToolSpec(
                name="export_intuition_db",
                description="Export intuition tables to CSV files.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "db_path": {"type": "string"},
                        "artifact_root": {"type": "string"},
                    },
                    "required": ["db_path", "artifact_root"],
                },
            ),
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "read_workspace_text":
            path = self._resolve_allowed_path(arguments["path"], mode="read")
            return {"path": str(path), "content": path.read_text(encoding="utf-8")}
        if name == "write_workspace_text":
            path = self._resolve_allowed_path(arguments["path"], mode="write")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(arguments["content"]), encoding="utf-8")
            return {"path": str(path), "written": True}
        if name == "query_intuition_db":
            sql = str(arguments["sql"]).strip()
            self._ensure_readonly_sql(sql)
            repo = IntuitionRepository(self._resolve_any_path(arguments["db_path"]))
            try:
                rows = repo._fetchall(sql)  # noqa: SLF001
                return {"rows": [dict(row) for row in rows], "row_count": len(rows)}
            finally:
                repo.close()
        if name == "enqueue_intuition_job":
            job_type = str(arguments["job_type"])
            self._ensure_safe_job_type(job_type)
            repo = IntuitionRepository(self._resolve_any_path(arguments["db_path"]))
            try:
                job_id = repo.enqueue_job(
                    job_type=job_type,
                    target_type=str(arguments["target_type"]),
                    target_id=str(arguments["target_id"]),
                    payload=dict(arguments["payload"]),
                )
                return {"job_id": job_id}
            finally:
                repo.close()
        if name == "run_intuition_worker_once":
            handled = run_once(
                db_path=str(self._resolve_any_path(arguments["db_path"])),
                llm_config=str(self._resolve_allowed_path(arguments["llm_config"], mode="read")),
                crawler_policy_path=str(self._resolve_allowed_path(arguments["crawler_policy"], mode="read")),
                source_config_path=str(self._resolve_allowed_path(arguments["source_config"], mode="read")),
                artifact_root=str(self._resolve_allowed_path(arguments["artifact_root"], mode="write")),
            )
            return {"handled": handled}
        if name == "make_preference_tasks":
            repo = IntuitionRepository(self._resolve_any_path(arguments["db_path"]))
            try:
                output = build_preference_tasks(
                    repo,
                    race_id=str(arguments["race_id"]),
                    artifact_root=self._resolve_allowed_path(arguments["artifact_root"], mode="write"),
                )
                return {"output_path": str(output)}
            finally:
                repo.close()
        if name == "export_intuition_db":
            db_path = str(self._resolve_any_path(arguments["db_path"]))
            artifact_root = str(self._resolve_allowed_path(arguments["artifact_root"], mode="write"))
            export_db_main_args = ["--db-path", db_path, "--artifact-root", artifact_root]
            _run_cli_main(export_db_main, export_db_main_args)
            return {"artifact_root": artifact_root}
        raise KeyError(f"unknown tool: {name}")

    def spec_json(self) -> str:
        tools = [
            {
                "name": item.name,
                "description": item.description,
                "input_schema": item.input_schema,
            }
            for item in self.list_tools()
        ]
        return json.dumps({"tools": tools}, ensure_ascii=False, indent=2)

    def _resolve_any_path(self, path_value: str | Path) -> Path:
        path = Path(path_value)
        if path.is_absolute():
            return path
        return (self.workspace_root / path).resolve()

    def _resolve_allowed_path(self, path_value: str | Path, *, mode: str) -> Path:
        path = self._resolve_any_path(path_value)
        roots = self.read_roots if mode == "read" else self.write_roots
        for root in roots:
            root_resolved = root.resolve()
            try:
                path.relative_to(root_resolved)
                return path
            except ValueError:
                continue
        raise PermissionError(f"path not allowed for {mode}: {path}")

    def _ensure_readonly_sql(self, sql: str) -> None:
        lowered = sql.lower()
        if not lowered.startswith("select "):
            raise PermissionError("only SELECT queries are allowed")
        banned_tokens = [" drop ", " delete ", " update ", " insert ", " alter ", " pragma ", " attach "]
        if any(token in f" {lowered} " for token in banned_tokens):
            raise PermissionError("unsafe SQL token detected")

    def _ensure_safe_job_type(self, job_type: str) -> None:
        allowed = {
            "fetch_document",
            "summarize_document",
            "extract_observations",
            "link_entities",
            "build_situation_case",
            "retrieve_similar_cases",
            "reason_case",
            "generate_race_report",
            "add_postmortem",
            "compile_corpus_digest",
        }
        if job_type not in allowed:
            raise PermissionError(f"job_type not allowed: {job_type}")


def _run_cli_main(main_func: Any, argv: list[str]) -> None:
    import sys

    previous = sys.argv[:]
    try:
        sys.argv = ["tool"] + argv
        main_func()
    finally:
        sys.argv = previous
