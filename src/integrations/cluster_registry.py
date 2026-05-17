"""
Регистр динамических «классов ошибок» (центроиды SBERT + связь с Jira).

Каждый класс — запись:
    {class_key, jira_key, centroid (унит-вектор), n_examples, last_seen}

`state.json` — локальный кеш для быстрого матчинга по cosine-distance
(1 - cos_sim). Векторизованный матчинг окна эмбеддингов: :meth:`ClusterRegistry.match_batch`.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Нормализует одномерный вектор. Возвращает копию."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        return v
    return v / n


@dataclass
class ClassRecord:
    class_key: str
    jira_key: str
    centroid: np.ndarray                              
    n_examples: int = 1
    last_seen: str = field(default_factory=_utc_now_iso)

    def to_json(self) -> dict[str, object]:
        return {
            "class_key": self.class_key,
            "jira_key": self.jira_key,
            "centroid": [float(x) for x in self.centroid.tolist()],
            "n_examples": int(self.n_examples),
            "last_seen": self.last_seen,
        }

    @classmethod
    def from_json(cls, obj: dict[str, object]) -> "ClassRecord":
        return cls(
            class_key=str(obj["class_key"]),
            jira_key=str(obj.get("jira_key") or ""),
            centroid=_l2_normalize(np.asarray(obj.get("centroid") or [], dtype=np.float32)),
            n_examples=int(obj.get("n_examples") or 1),
            last_seen=str(obj.get("last_seen") or _utc_now_iso()),
        )


@dataclass
class MatchResult:
    record: ClassRecord
    distance: float


class ClusterRegistry:
    """
    Регистр классов с центроидами в `state.json`.

    `default_threshold` — порог cosine-distance (1 - cos_sim), при котором мы
    считаем новый embedding «принадлежащим» классу. Унит-векторы → cos_sim в
    [-1, 1], cosine-distance в [0, 2].
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        state_path: Path,
        *,
        default_threshold: float = 0.20,
        key_prefix: str = "cluster_",
    ) -> None:
        self.state_path = Path(state_path)
        self.default_threshold = float(default_threshold)
        self.key_prefix = key_prefix

        self._lock = threading.Lock()
        self._classes: List[ClassRecord] = []
        self._by_key: dict[str, ClassRecord] = {}
        self._seen_sentry_ids: set[str] = set()
        self._next_id: int = 1
        self._last_pulled_at: Optional[str] = None

    def load(self) -> None:
        """Загрузить state.json. Если файла нет — оставить пустое состояние."""
        with self._lock:
            self._classes = []
            self._by_key = {}
            self._seen_sentry_ids = set()
            self._next_id = 1
            self._last_pulled_at = None

            if not self.state_path.is_file():
                log.info("state.json не найден, начинаем с пустого регистра: %s", self.state_path)
                return

            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("Не удалось прочитать %s (%s) — пустой регистр", self.state_path, exc)
                return

            for c in (data.get("classes") or []):
                try:
                    rec = ClassRecord.from_json(c)
                except Exception as exc:                
                    log.warning("Пропуск битой записи: %s (%s)", c, exc)
                    continue
                self._classes.append(rec)
                self._by_key[rec.class_key] = rec

            self._seen_sentry_ids = set(str(x) for x in (data.get("seen_sentry_ids") or []))
            self._next_id = int(data.get("next_id") or (len(self._classes) + 1))
            self._last_pulled_at = data.get("last_pulled_at") or None
            log.info(
                "Загружен state.json: классов=%d, seen=%d, next_id=%d",
                len(self._classes),
                len(self._seen_sentry_ids),
                self._next_id,
            )

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "next_id": int(self._next_id),
            "last_pulled_at": self._last_pulled_at or _utc_now_iso(),
            "classes": [r.to_json() for r in self._classes],
            "seen_sentry_ids": sorted(self._seen_sentry_ids),
        }
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def is_seen(self, sentry_id: str) -> bool:
        if not sentry_id:
            return False
        with self._lock:
            return sentry_id in self._seen_sentry_ids

    def mark_seen(self, sentry_ids: Iterable[str]) -> None:
        with self._lock:
            for sid in sentry_ids:
                if sid:
                    self._seen_sentry_ids.add(str(sid))

    def apply_preserved_meta(self, *, seen_sentry_ids: Iterable[str], next_id: int) -> None:
        """После пересборки классов: восстановить seen и счётчик cluster_NNN."""
        with self._lock:
            self._seen_sentry_ids = {str(x).strip() for x in seen_sentry_ids if str(x).strip()}
            self._next_id = max(1, int(next_id))

    def set_last_pulled_at(self, ts_iso: Optional[str] = None) -> None:
        with self._lock:
            self._last_pulled_at = ts_iso or _utc_now_iso()

    def has_class(self, class_key: str) -> bool:
        with self._lock:
            return class_key in self._by_key

    def get(self, class_key: str) -> Optional[ClassRecord]:
        with self._lock:
            rec = self._by_key.get(class_key)
            if rec is None:
                return None
            return ClassRecord(
                class_key=rec.class_key,
                jira_key=rec.jira_key,
                centroid=rec.centroid.copy(),
                n_examples=rec.n_examples,
                last_seen=rec.last_seen,
            )

    def classes(self) -> list[ClassRecord]:
        with self._lock:
            return list(self._classes)

    def match(self, embedding: np.ndarray, *, threshold: Optional[float] = None) -> Optional[MatchResult]:
        """Найти ближайший класс по cosine-distance. Возвращает None если ничего < threshold."""
        thr = self.default_threshold if threshold is None else float(threshold)
        emb = _l2_normalize(np.asarray(embedding, dtype=np.float32))

        with self._lock:
            if not self._classes:
                return None
            cents = np.vstack([r.centroid for r in self._classes])
            sims = cents @ emb
            dists = 1.0 - sims
            idx = int(np.argmin(dists))
            d = float(dists[idx])
            if d > thr:
                return None
            rec = self._classes[idx]
            return MatchResult(
                record=ClassRecord(
                    class_key=rec.class_key,
                    jira_key=rec.jira_key,
                    centroid=rec.centroid.copy(),
                    n_examples=rec.n_examples,
                    last_seen=rec.last_seen,
                ),
                distance=d,
            )

    def match_batch(
        self,
        embeddings: np.ndarray,
        *,
        threshold: Optional[float] = None,
    ) -> Tuple[list[Optional[str]], list[float], list[str], list[float]]:
        thr = self.default_threshold if threshold is None else float(threshold)
        em = np.asarray(embeddings, dtype=np.float32)
        if em.ndim != 2:
            raise ValueError("match_batch: ожидается матрица (N, d)")
        n = int(em.shape[0])
        if n == 0:
            return [], [], [], []

        norms = np.linalg.norm(em, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        em = em / norms

        with self._lock:
            if not self._classes:
                return (
                    [None] * n,
                    [1.0] * n,
                    [""] * n,
                    [2.0] * n,
                )
            cents = np.vstack([r.centroid for r in self._classes]).astype(np.float32, copy=False)
            keys = [r.class_key for r in self._classes]

        dists = 1.0 - (em @ cents.T)
        idx = np.argmin(dists, axis=1).astype(np.int64, copy=False)
        row = np.arange(n, dtype=np.int64)
        nearest_d = dists[row, idx]

        hit_keys: list[Optional[str]] = []
        hit_dists: list[float] = []
        nearest_keys: list[str] = []
        nearest_dists: list[float] = []
        for i in range(n):
            j = int(idx[i])
            nd = float(nearest_d[i])
            nk = str(keys[j])
            nearest_keys.append(nk)
            nearest_dists.append(nd)
            if nd > thr:
                hit_keys.append(None)
            else:
                hit_keys.append(nk)
            hit_dists.append(nd)
        return hit_keys, hit_dists, nearest_keys, nearest_dists

    def nearest(self, embedding: np.ndarray) -> Optional[MatchResult]:
        """Ближайший класс по cosine-distance без фильтра по порогу."""
        emb = _l2_normalize(np.asarray(embedding, dtype=np.float32))
        with self._lock:
            if not self._classes:
                return None
            cents = np.vstack([r.centroid for r in self._classes])
            sims = cents @ emb
            dists = 1.0 - sims
            idx = int(np.argmin(dists))
            d = float(dists[idx])
            rec = self._classes[idx]
            return MatchResult(
                record=ClassRecord(
                    class_key=rec.class_key,
                    jira_key=rec.jira_key,
                    centroid=rec.centroid.copy(),
                    n_examples=rec.n_examples,
                    last_seen=rec.last_seen,
                ),
                distance=d,
            )

    def next_class_key(self) -> str:
        """Сгенерировать следующий стабильный class_key. Не сохраняет state."""
        with self._lock:
            return self._allocate_key_locked()

    def _allocate_key_locked(self) -> str:
        while True:
            candidate = f"{self.key_prefix}{self._next_id:03d}"
            self._next_id += 1
            if candidate not in self._by_key:
                return candidate

    def register(
        self,
        *,
        class_key: str,
        jira_key: str,
        embedding: np.ndarray,
    ) -> ClassRecord:
        """Создать новую запись (centroid = embedding нормированный). Не сохраняет на диск."""
        emb = _l2_normalize(np.asarray(embedding, dtype=np.float32))
        with self._lock:
            if class_key in self._by_key:
                raise ValueError(f"class_key уже существует: {class_key}")
            rec = ClassRecord(
                class_key=class_key,
                jira_key=jira_key,
                centroid=emb,
                n_examples=1,
                last_seen=_utc_now_iso(),
            )
            self._classes.append(rec)
            self._by_key[class_key] = rec
            return rec

    def update_centroid(self, class_key: str, embedding: np.ndarray) -> Optional[ClassRecord]:
        """Инкрементальное среднее (running mean) + нормировка. Не сохраняет на диск."""
        emb = _l2_normalize(np.asarray(embedding, dtype=np.float32))
        with self._lock:
            rec = self._by_key.get(class_key)
            if rec is None:
                return None
            n = max(int(rec.n_examples), 1)
            new_cent = (rec.centroid * n + emb) / (n + 1)
            rec.centroid = _l2_normalize(new_cent)
            rec.n_examples = n + 1
            rec.last_seen = _utc_now_iso()
            return rec

    def set_jira_key(self, class_key: str, jira_key: str) -> None:
        with self._lock:
            rec = self._by_key.get(class_key)
            if rec is None:
                raise KeyError(class_key)
            rec.jira_key = jira_key
