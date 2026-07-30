from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib import request

import yaml

from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.llm.json_guard import parse_json_response


class LocalLLMClient:
    def __init__(self, config_path: str | Path, repository: IntuitionRepository) -> None:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        self.provider = str(raw.get("provider", "openai_compatible"))
        self.base_url = str(raw.get("base_url", "http://127.0.0.1:11434"))
        self.model_name = str(raw.get("model", "qwen2.5:7b-instruct"))
        self.temperature = float(raw.get("temperature", 0.1))
        self.timeout_seconds = int(raw.get("timeout_seconds", 60))
        self.max_retries = int(raw.get("max_retries", 2))
        self.repository = repository

    def run_json(
        self,
        *,
        prompt: str,
        job_id: str | None,
    ) -> dict[str, Any] | list[Any]:
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        last_error: str | None = None
        last_response = ""
        for _attempt in range(self.max_retries + 1):
            try:
                last_response = self._request_text(prompt)
                parsed = parse_json_response(last_response)
                self.repository.add_llm_run(
                    job_id=job_id,
                    model_name=self.model_name,
                    prompt_hash=prompt_hash,
                    prompt_text=prompt,
                    response_text=last_response,
                    parsed_json=parsed,
                    status="done",
                    error=None,
                )
                return parsed
            except Exception as exc:  # pragma: no cover - exercised via retry path
                last_error = str(exc)
        self.repository.add_llm_run(
            job_id=job_id,
            model_name=self.model_name,
            prompt_hash=prompt_hash,
            prompt_text=prompt,
            response_text=last_response,
            parsed_json=None,
            status="failed",
            error=last_error,
        )
        raise RuntimeError(last_error or "llm request failed")

    def _request_text(self, prompt: str) -> str:
        if self.provider == "ollama":
            url = f"{self.base_url.rstrip('/')}/api/chat"
            payload = {
                "model": self.model_name,
                "stream": False,
                "format": "json",
                "options": {"temperature": self.temperature},
                "messages": [{"role": "user", "content": prompt}],
            }
            data = self._request_json(url, payload)
            message = data.get("message", {})
            if not isinstance(message, dict):
                raise ValueError("invalid ollama response")
            return str(message.get("content", ""))
        url = f"{self.base_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        data = self._request_json(url, payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("invalid openai-compatible response")
        message = choices[0].get("message", {})
        if not isinstance(message, dict):
            raise ValueError("missing response message")
        return str(message.get("content", ""))

    def _request_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=self.timeout_seconds) as response:
            body = response.read().decode("utf-8")
        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise ValueError("expected json object response")
        return parsed
