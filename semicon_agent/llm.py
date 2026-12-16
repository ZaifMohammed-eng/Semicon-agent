"""OpenAI-compatible chat client with JSON-schema constrained output (vLLM, Ollama, llama.cpp,
or any hosted endpoint). Every reply is parsed and validated; failures are fed back for a retry."""
from __future__ import annotations

import json
import os
import re

import httpx


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg):
        self.cfg = cfg.llm
        self.enabled = bool(self.cfg.enabled)

    def chat_json(self, system: str, user: str, schema: dict, model: str | None = None,
                  validate=None, retries: int = 2) -> dict:
        if not self.enabled:
            raise LLMError("LLM disabled in config")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = os.environ.get(self.cfg.api_key_env, "not-needed")
        last_err = None
        for _ in range(retries + 1):
            body = {
                "model": model or self.cfg.model,
                "messages": messages,
                "temperature": float(self.cfg.temperature),
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "out", "schema": schema, "strict": True}},
                "guided_json": schema,          # vLLM extension; ignored by other servers
            }
            r = httpx.post(self.cfg.base_url.rstrip("/") + "/chat/completions", json=body,
                           headers={"Authorization": f"Bearer {key}"}, timeout=float(self.cfg.timeout_s))
            if r.status_code == 400 and "guided_json" in r.text:
                body.pop("guided_json")
                r = httpx.post(self.cfg.base_url.rstrip("/") + "/chat/completions", json=body,
                               headers={"Authorization": f"Bearer {key}"}, timeout=float(self.cfg.timeout_s))
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"] or ""
            try:
                data = json.loads(_strip_fences(content))
                if validate:
                    validate(data)
                return data
            except Exception as err:      # malformed or invalid: show the model its error and retry
                last_err = err
                messages += [{"role": "assistant", "content": content},
                             {"role": "user", "content": f"Your reply was rejected: {err}. "
                                                         "Return only JSON matching the schema."}]
        raise LLMError(f"no valid JSON after {retries + 1} attempts: {last_err}")


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text.strip()
