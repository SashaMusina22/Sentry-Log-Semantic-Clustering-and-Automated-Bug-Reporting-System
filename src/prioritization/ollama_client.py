"""Минимальный клиент Ollama: /api/chat с format=json."""

from __future__ import annotations

import json
from typing import Any

import requests


def ollama_chat_json(
    *,
    base_url: str,
    model: str,
    system: str,
    user: str,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": "json",
    }
    r = requests.post(url, json=payload, timeout=timeout_sec)
    r.raise_for_status()
    body = r.json()
    content = body.get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Пустой ответ Ollama: {body!r}")
    return json.loads(content)
