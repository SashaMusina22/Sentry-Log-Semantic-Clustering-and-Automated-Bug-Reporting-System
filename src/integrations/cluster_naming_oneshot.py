"""
LLM-именование одного нового класса (для апробационного цикла).

Использует `prioritization.pipeline.name_clusters_ollama` (Ollama).

Если Ollama недоступен или вернул ошибку — функция возвращает простой
fallback (`title=f"[ML-cluster {class_key}] <первые 80 символов>"`,
`description` = список первых N логов).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class NameAndDescription:
    summary: str
    description: str
    source: str                         


def _fallback(class_key: str, titles: list[str]) -> NameAndDescription:
    head = (titles[0] if titles else "").strip().replace("\n", " ")[:80] or class_key
    summary = f"[ML-cluster {class_key}] {head}"
    desc_lines = [f"Технический ключ кластера: {class_key}", "", "Примеры логов:"]
    for t in titles[:8]:
        desc_lines.append(f"- {t[:500]}")
    return NameAndDescription(summary=summary, description="\n".join(desc_lines), source="fallback")


def name_one(
    *,
    class_key: str,
    titles: list[str],
    ollama_base: Optional[str] = None,
    ollama_model: Optional[str] = None,
    use_ollama: bool = True,
) -> NameAndDescription:
    """
    Сгенерировать `summary` + `description` для новой Jira-задачи.

    Аргументы Ollama по умолчанию читаются из переменных окружения
    `OLLAMA_HOST` (default `http://127.0.0.1:11434`) и `OLLAMA_MODEL`
    (default `llama3:latest`).
    """
    safe_titles = [str(t).strip() for t in titles if str(t).strip()]
    if not safe_titles:
        return _fallback(class_key, [])

    if not use_ollama:
        return _fallback(class_key, safe_titles)

    base = (ollama_base or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
    model = ollama_model or os.environ.get("OLLAMA_MODEL", "llama3:latest")

    try:
        from prioritization.pipeline import name_clusters_ollama
    except Exception as exc:                
        log.warning("Не удалось импортировать prioritization.pipeline (%s) — fallback", exc)
        return _fallback(class_key, safe_titles)

    try:
        rows = name_clusters_ollama(
            samples={0: safe_titles[:8]},
            ollama_base=base,
            ollama_model=model,
        )
    except Exception as exc:                
        log.warning("Ollama недоступен (%s) — fallback", exc)
        return _fallback(class_key, safe_titles)

    if not rows:
        return _fallback(class_key, safe_titles)
    row = rows[0]
    title_ru = str(row.get("title_ru") or "").strip()
    description_ru = str(row.get("description_ru") or "").strip()
    if not title_ru:
        return _fallback(class_key, safe_titles)

    summary = f"[ML-cluster {class_key}] {title_ru}"[:254]
    description_parts = [
        f"*Технический ключ кластера:* {class_key}",
        "",
        description_ru or "(Ollama не вернул описание)",
        "",
        "Примеры логов:",
    ]
    for t in safe_titles[:8]:
        description_parts.append(f"- {t[:500]}")
    return NameAndDescription(
        summary=summary,
        description="\n".join(description_parts),
        source="ollama",
    )
