"""Single place for the orchestrator's JSON-mode LLM calls."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


def llm_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY", "").strip())


async def call_llm_json(
    system_prompt: str,
    user_payload: dict[str, Any],
    *,
    model: str | None = None,
    timeout_sec: float = 25.0,
) -> dict[str, Any] | None:
    """Return the model's JSON object, or None when no API key is configured."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    chosen_model = (
        model or os.environ.get("ORCHESTRATOR_LLM_MODEL", "gpt-4o-mini")
    ).strip() or "gpt-4o-mini"

    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        resp = await client.post(
            OPENAI_CHAT_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": chosen_model,
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, default=str)},
                ],
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("LLM returned JSON that is not an object.")
    return parsed
