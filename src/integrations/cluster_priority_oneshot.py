"""
LLM-приоритизация одного нового кластера (для апробационного цикла).

Берёт примеры логов и (уже
сгенерированные ранее) name/description кластера, вызывает Ollama тем же
системным промтом, что и `prioritization.pipeline.llm_priorities_ollama`,
и возвращает `priority_band ∈ {P0..P4}` + `rationale_ru`.

При недоступности Ollama / некорректном ответе — fallback P3 с пометкой,
что нужна ручная проверка. Цикл апробации никогда не падает из-за LLM.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

_VALID_PRIORITY_BANDS = frozenset({"P0", "P1", "P2", "P3", "P4"})

PRIORITY_BAND_TO_JIRA: dict[str, str] = {
    "P0": "Highest",
    "P1": "High",
    "P2": "Medium",
    "P3": "Low",
    "P4": "Lowest",
}


@dataclass
class PriorityDecision:
    priority_band: str
    rationale_ru: str
    source: str                         

    @property
    def jira_priority(self) -> str:
        return PRIORITY_BAND_TO_JIRA.get(self.priority_band, "Medium")


def _fallback(reason: str) -> PriorityDecision:
    return PriorityDecision(
        priority_band="P3",
        rationale_ru=(
            "Автоматический выбор: P3 (нейтральный) — "
            f"LLM-приоритизация недоступна или некорректна ({reason}). "
            "Требуется ручная проверка."
        ),
        source="fallback",
    )


def assign_priority_one(
    *,
    class_key: str,
    titles: list[str],
    title_ru: str = "",
    description_ru: str = "",
    ollama_base: Optional[str] = None,
    ollama_model: Optional[str] = None,
    use_ollama: bool = True,
    count: Optional[int] = None,
    rule_score: Optional[float] = None,
) -> PriorityDecision:
    """Определить приоритет нового кластера по нескольким примерам логов.

    Использует тот же системный промт, что и
    `prioritization.pipeline.llm_priorities_ollama`, но в режиме «одного
    кластера» — без массива scores/наборов.

    Если заданы ``count`` и ``rule_score``, они подставляются в контекст LLM
    (частота/скоринг); иначе — число примеров = len(titles), rule_score=0.5
    (прежнее поведение).
    """
    safe_titles = [str(t).strip() for t in titles if str(t).strip()]
    if not safe_titles:
        return _fallback("нет примеров логов")
    if not use_ollama:
        return _fallback("Ollama отключён флагом")

    base = (ollama_base or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
    model = ollama_model or os.environ.get("OLLAMA_MODEL", "llama3:latest")

    try:
        from prioritization.pipeline import llm_priorities_ollama
    except Exception as exc:                
        log.warning("Не удалось импортировать prioritization.pipeline (%s) — fallback", exc)
        return _fallback("импорт pipeline не удался")

    import pandas as pd                                                                         

    names = [
        {
            "cluster_id": 0,
            "cluster_key": class_key,
            "title_ru": title_ru or class_key,
            "description_ru": description_ru or "",
        }
    ]
    cnt = int(count) if count is not None else len(safe_titles)
    rs = float(rule_score) if rule_score is not None else 0.5
    scores = pd.DataFrame(
        [{"cluster_id": 0, "count": cnt, "rule_score": rs}]
    )
    samples = {0: safe_titles[:8]}

    try:
        rows = llm_priorities_ollama(
            names=names,
            scores=scores,
            samples=samples,
            ollama_base=base,
            ollama_model=model,
        )
    except Exception as exc:                
        log.warning("Ollama priority недоступен (%s) — fallback", exc)
        return _fallback("Ollama priority недоступен")

    if not rows:
        return _fallback("LLM не вернул строк")
    row = rows[0]
    band = str(row.get("priority_band", "")).strip().upper()
    rationale = str(row.get("rationale_ru", "")).strip()
    if band not in _VALID_PRIORITY_BANDS or not rationale:
        return _fallback("ответ LLM не валиден")
    return PriorityDecision(priority_band=band, rationale_ru=rationale, source="ollama")
