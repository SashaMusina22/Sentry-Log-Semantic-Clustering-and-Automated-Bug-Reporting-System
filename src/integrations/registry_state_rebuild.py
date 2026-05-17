"""
Пересборка ``state.json`` под новую SBERT-модель из размеченных примеров.

Используется после ``finetune_from_assignments_xlsx``: центроиды считаются заново
(``clean_log_hybrid`` + encode), при этом из старого state по ``class_key`` переносятся
``jira_key`` и ``seen_sentry_ids`` (чтобы не дублировать задачи в Jira).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from clean_log_hybrid import clean_log_hybrid
from integrations.cluster_registry import ClusterRegistry

log = logging.getLogger(__name__)

_CLUSTER_NUM_RE = re.compile(r"^cluster_(\d+)$", re.IGNORECASE)


def _compute_next_id(class_keys: list[str], floor: int = 1) -> int:
    best = int(floor)
    for k in class_keys:
        m = _CLUSTER_NUM_RE.match(str(k).strip())
        if m:
            best = max(best, int(m.group(1)) + 1)
    return best


def _load_previous_state_meta(state_path: Path) -> tuple[dict[str, str], set[str], int]:
    """jira_by_class_key, seen_sentry_ids, next_id floor."""
    if not state_path.is_file():
        return {}, set(), 1
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Не прочитан старый state %s (%s) — пересборка без merge", state_path, exc)
        return {}, set(), 1
    jira_map: dict[str, str] = {}
    for c in data.get("classes") or []:
        if not isinstance(c, dict):
            continue
        ck = str(c.get("class_key") or "").strip()
        jk = str(c.get("jira_key") or "").strip()
        if ck and jk:
            jira_map[ck] = jk
    seen = set(str(x) for x in (data.get("seen_sentry_ids") or []) if str(x).strip())
    next_id = int(data.get("next_id") or 1)
    return jira_map, seen, next_id


def _groups_from_dataframe(
    df: pd.DataFrame,
    *,
    title_col: str,
    class_col: str,
    max_per_class: int,
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    cap = max(1, int(max_per_class))
    for _, row in df.iterrows():
        gt = str(row.get(class_col, "")).strip()
        raw = str(row.get(title_col, "")).strip()
        if not gt or not raw:
            continue
        c = clean_log_hybrid(raw).strip() or raw.lower().strip()
        if not c:
            continue
        lst = groups.setdefault(gt, [])
        if c not in lst and len(lst) < cap:
            lst.append(c)
    return groups


def rebuild_registry_state_from_dataframe(
    *,
    model_path: Path | str,
    state_path: Path,
    df: pd.DataFrame,
    title_col: str = "название_ошибки",
    class_col: str = "эталонный_класс",
    max_per_class: int = 200,
    batch_size: int = 16,
    merge_previous_state: bool = True,
    default_threshold: float = 0.20,
) -> dict[str, Any]:
    """
  Пересобрать ``state.json`` для ``ml_cluster_loop`` под модель ``model_path``.

  Returns:
      Краткая статистика для логов / version_manager stats.
    """
    from sentence_transformers import SentenceTransformer

    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    jira_map: dict[str, str] = {}
    seen: set[str] = set()
    next_floor = 1
    if merge_previous_state:
        jira_map, seen, next_floor = _load_previous_state_meta(state_path)

    groups = _groups_from_dataframe(
        df, title_col=title_col, class_col=class_col, max_per_class=max_per_class
    )
    if not groups:
        raise ValueError(
            f"Нет групп для state: колонки {title_col!r}, {class_col!r} в DataFrame"
        )

    log.info(
        "Пересборка state: модель=%s путь=%s классов=%d merge_jira=%s seen=%d",
        model_path,
        state_path,
        len(groups),
        merge_previous_state,
        len(seen),
    )

    model = SentenceTransformer(str(model_path))
    registry = ClusterRegistry(
        state_path,
        default_threshold=default_threshold,
    )

    for class_key in sorted(groups.keys()):
        texts = groups[class_key]
        emb = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        centroid = emb.mean(axis=0)
        n = float(np.linalg.norm(centroid))
        if n > 0:
            centroid = centroid / n
        jira_key = jira_map.get(class_key, "") if merge_previous_state else ""
        registry.register(
            class_key=class_key,
            jira_key=jira_key,
            embedding=centroid,
        )
        for row_emb in emb[1:]:
            registry.update_centroid(class_key, row_emb)

    all_keys = list(groups.keys())
    registry.apply_preserved_meta(
        seen_sentry_ids=seen if merge_previous_state else [],
        next_id=_compute_next_id(all_keys, floor=next_floor),
    )
    registry.set_last_pulled_at()
    registry.save()

    preserved_seen = len(seen) if merge_previous_state else 0
    meta = {
        "state_path": str(state_path),
        "state_classes": len(groups),
        "state_merge_previous": merge_previous_state,
        "state_jira_keys_restored": sum(1 for k in groups if jira_map.get(k)),
        "state_seen_sentry_ids": preserved_seen,
        "state_next_id": _compute_next_id(all_keys, floor=next_floor),
    }
    log.info("state.json пересобран: %s", meta)
    return meta


def rebuild_registry_state_from_xlsx(
    *,
    model_path: Path | str,
    state_path: Path,
    xlsx: Path,
    sheet: Optional[str | int] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    df = pd.read_excel(Path(xlsx), sheet_name=0 if sheet is None else sheet, engine="openpyxl")
    return rebuild_registry_state_from_dataframe(
        model_path=model_path,
        state_path=state_path,
        df=df,
        **kwargs,
    )
