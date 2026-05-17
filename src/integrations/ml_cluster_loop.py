"""
Периодический цикл: Sentry (REST) → clean_log_hybrid → SBERT → Jira.

Запуск: ``PYTHONPATH=src python -m integrations.ml_cluster_loop --help``
Состояние реестра: ``data/ml_cluster_loop/state.json`` (при первом запуске — из ``state.baseline.json``).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from clean_log_hybrid import clean_log_hybrid
from integrations.cluster_naming_oneshot import name_one
from integrations.cluster_priority_oneshot import PriorityDecision, assign_priority_one
from integrations.cluster_registry import ClusterRegistry
from integrations.jira_parallel import run_pool
from integrations.jira_client import JiraClient
from integrations.jira_ext import (
    append_plain_to_issue_description,
    build_active_cluster_issue_index,
    create_issue_with_ml_key,
    ensure_ml_cluster_trace_labels,
    ensure_retraining_parent_issue,
    ensure_single_retraining_parent_issue,
    search_issue_by_ml_key_in_statuses,
)
from integrations.sentry_fetch_window import fetch_recent, issue_permalink, issue_title
from integrations.sentry_level_query import sentry_level_filter_suffix

log = logging.getLogger("integrations.ml_cluster_loop")

_DEFAULT_CLUSTER_ACTIVE_STATUSES: tuple[str, ...] = ("К выполнению", "В работе")

PRIORITY_WEIGHT_FREQ = 0.1
PRIORITY_WEIGHT_SEM = 0.9


def _sentry_issue_level_semantic_norm(issue: dict[str, Any]) -> float:
    """Нормализованная «семантическая» серьёзность события по уровню Sentry [0..1]."""
    lv = str(issue.get("level") or "").strip().lower()
    if not lv:
        meta = issue.get("metadata") or {}
        t = meta.get("type")
        if isinstance(t, str) and t.strip():
            lv = t.strip().lower()
    return {
        "fatal": 1.0,
        "critical": 1.0,
        "error": 0.88,
        "warning": 0.55,
        "info": 0.22,
        "debug": 0.12,
    }.get(lv, 0.5)


def _priority_count_and_rule_score(
    issues: list[dict[str, Any]],
    *,
    max_issues_this_tick: int,
) -> tuple[int, float]:
    """
    count — число событий в кластере за тик; rule_score — смесь частоты и severity.

    freq_norm = count / max(кластеров в этом тике), sem = max(level-norm по issues).
    """
    n = len(issues)
    freq_norm = float(n) / float(max(1, max_issues_this_tick))
    sem = max((_sentry_issue_level_semantic_norm(i) for i in issues), default=0.5)
    rule = PRIORITY_WEIGHT_FREQ * freq_norm + PRIORITY_WEIGHT_SEM * sem
    return n, float(min(1.0, max(0.0, rule)))




def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("Нужен python-dotenv (см. requirements.txt).", file=sys.stderr)
        sys.exit(1)
    load_dotenv(_project_root() / ".env")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_title_ru(summary: str) -> str:
    """Из `[ML-cluster cluster_NNN] Название на русском` достать только название."""
    if not summary:
        return ""
    s = summary.strip()
    if s.startswith("[ML-cluster"):
        idx = s.find("]")
        if idx != -1:
            return s[idx + 1 :].strip()
    return s


def _extract_description_ru(description: str) -> str:
    """Описание для приоритизатора — берём текст до блока «Примеры логов:»."""
    if not description:
        return ""
    marker = "Примеры логов:"
    pos = description.find(marker)
    head = description[:pos] if pos != -1 else description
    cleaned: list[str] = []
    for line in head.splitlines():
        if line.strip().startswith("*Технический ключ кластера:"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _parse_sentry_dsn(dsn: str) -> tuple[str, int]:
    """(api0, numeric project_id) из SENTRY_DSN."""
    u = urlparse(dsn.strip())
    if u.scheme not in ("https", "http") or not u.hostname:
        raise ValueError("Некорректный SENTRY_DSN")
    seg = [s for s in u.path.split("/") if s]
    if not seg:
        raise ValueError("В SENTRY_DSN нет numeric project id в path")
    project_id = int(seg[0])
    host = u.hostname
    if "ingest.de.sentry.io" in host:
        api0 = "https://de.sentry.io/api/0"
    elif "ingest.us.sentry.io" in host:
        api0 = "https://us.sentry.io/api/0"
    elif "ingest.sentry.io" in host:
        api0 = "https://sentry.io/api/0"
    else:
        api0 = (os.environ.get("SENTRY_API_BASE") or "").rstrip("/")
        if not api0:
            raise ValueError(
                "Не удалось определить Sentry API из DSN; задайте SENTRY_API_BASE."
            )
    return api0, project_id


def _ensure_state_from_baseline(state_path: Path) -> None:
    """Если ``state.json`` отсутствует, копируем ``state.baseline.json`` из того же каталога."""
    if state_path.is_file():
        return
    baseline = state_path.parent / "state.baseline.json"
    if not baseline.is_file():
        log.info(
            "Нет %s и нет базового %s — реестр начнётся пустым.",
            state_path.name,
            baseline.name,
        )
        return
    import shutil

    state_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(baseline, state_path)
    log.info(
        "Первый запуск: скопирован базовый реестр %s → %s (см. %s/README.txt).",
        baseline.name,
        state_path.name,
        state_path.parent.as_posix(),
    )




class Config:
    def __init__(self, args: argparse.Namespace) -> None:
        self.root = _project_root()

        _pe = os.environ.get("ML_CLUSTER_PULL_EVERY", "").strip()
        self.pull_every = int(_pe) if _pe else int(args.pull_every)
        self.purpose_tag = (args.purpose_tag or os.environ.get("ML_CLUSTER_PURPOSE_TAG", "ml_cluster")).strip()
        base_query = (
            args.query
            or os.environ.get("ML_CLUSTER_SENTRY_QUERY", "")
            or f"vk_purpose:{self.purpose_tag}"
        ).strip()
        env_nl = os.environ.get("ML_CLUSTER_SENTRY_NO_LEVEL_FILTER", "").strip().lower()
        self.sentry_no_level_filter = bool(args.no_sentry_level_filter) or env_nl in (
            "1",
            "true",
            "yes",
            "on",
        )
        levels_csv = (getattr(args, "sentry_levels", "") or "").strip() or os.environ.get(
            "ML_CLUSTER_SENTRY_LEVELS", ""
        ).strip()
        if self.sentry_no_level_filter:
            self.sentry_level_suffix = ""
            self.sentry_query = base_query
        else:
            self.sentry_level_suffix = sentry_level_filter_suffix(levels_csv)
            self.sentry_query = f"{base_query} {self.sentry_level_suffix}".strip()
        _stats = os.environ.get("ML_CLUSTER_SENTRY_STATS_PERIOD", "").strip()
        self.stats_period = (_stats or (args.sentry_stats_period or "5m")).strip() or "5m"
        _smp = os.environ.get("ML_CLUSTER_SENTRY_MAX_PAGES", "").strip()
        self.sentry_max_pages = int(_smp) if _smp.isdigit() else int(getattr(args, "sentry_max_pages", 60) or 60)
        self.sentry_max_pages = max(1, min(self.sentry_max_pages, 200))

        model_rel = (os.environ.get("ML_CLUSTER_MODEL", "") or os.environ.get("SBERT_MODEL_PATH", "") or args.model or "models/sbert_finetuned_v5").strip()
        self.model_path = Path(model_rel)
        if not self.model_path.is_absolute():
            self.model_path = self.root / self.model_path

        if args.distance_threshold is not None:
            self.distance_threshold = float(args.distance_threshold)
        else:
            env_d = os.environ.get("ML_CLUSTER_DISTANCE_THRESHOLD", "").strip()
            self.distance_threshold = float(env_d) if env_d else 0.20

        state_dir = Path(
            args.state_dir
            or os.environ.get("ML_CLUSTER_STATE_DIR", "data/ml_cluster_loop")
        )
        if not state_dir.is_absolute():
            state_dir = self.root / state_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = state_dir / "state.json"

        self.iterations: Optional[int] = args.iterations
        self.no_pull = bool(args.no_pull)
        self.dry_run_jira = bool(args.dry_run_jira)
        self.use_ollama = not bool(args.no_ollama)
        self.batch_size = int(args.batch_size)
        _jw = os.environ.get("ML_CLUSTER_JIRA_WORKERS", "").strip()
        self.jira_workers = (
            int(_jw)
            if _jw.isdigit()
            else int(getattr(args, "jira_workers", 4) or 4)
        )
        self.jira_workers = max(1, min(self.jira_workers, 16))

        self.jira_base = os.environ.get("JIRA_BASE_URL", "").strip().rstrip("/")
        self.jira_email = os.environ.get("JIRA_EMAIL", "").strip()
        self.jira_token = os.environ.get("JIRA_API_TOKEN", "").strip()
        self.jira_project = (
            os.environ.get("JIRA_PROJECT_KEY", "").strip()
            or os.environ.get("JIRA_PROJECT", "").strip()
        )
        self.jira_issue_type = os.environ.get("JIRA_ISSUE_TYPE", "Task").strip() or "Task"
        self.jira_ml_field = os.environ.get("JIRA_ML_CLUSTER_FIELD", "").strip()
        extra_l = (args.jira_extra_labels or "").strip()
        if extra_l:
            self.jira_labels = [x.strip() for x in extra_l.split(",") if x.strip()]
        else:
            self.jira_labels = [
                x.strip() for x in os.environ.get("JIRA_LABELS", "ml_cluster").split(",") if x.strip()
            ]

        raw_active = (args.cluster_active_statuses or "").strip()
        env_active = os.environ.get("ML_CLUSTER_CLUSTER_ACTIVE_STATUSES", "").strip()
        combined = raw_active or env_active
        if combined:
            parsed = [x.strip() for x in combined.split(",") if x.strip()]
            self.cluster_issue_active_statuses = (
                list(parsed) if parsed else list(_DEFAULT_CLUSTER_ACTIVE_STATUSES)
            )
        else:
            self.cluster_issue_active_statuses = list(_DEFAULT_CLUSTER_ACTIVE_STATUSES)

        _no_rt = os.environ.get("ML_CLUSTER_NO_RETRAINING_SYNC", "").strip().lower() in ("1", "true", "yes")
        self.retraining_sync = not _no_rt and not bool(args.no_retraining_sync)
        self.retraining_summary = (
            os.environ.get("JIRA_RETRAINING_SUMMARY", "").strip() or "Дообучение модели"
        )
        raw_statuses = os.environ.get("JIRA_RETRAINING_ACTIVE_STATUSES", "").strip()
        if raw_statuses:
            self.retraining_statuses = [x.strip() for x in raw_statuses.split(",") if x.strip()]
        else:
            self.retraining_statuses = ["К выполнению", "В работе"]

        self.sentry_dsn = os.environ.get("SENTRY_DSN", "").strip()
        self.sentry_token = os.environ.get("SENTRY_AUTH_TOKEN", "").strip()
        self.sentry_org = os.environ.get("SENTRY_ORG", "").strip()

        self.bootstrap_csv = (args.bootstrap_csv or "").strip()
        if self.bootstrap_csv:
            p = Path(self.bootstrap_csv)
            if not p.is_absolute():
                p = self.root / p
            self.bootstrap_csv_path = p
            self.bootstrap_group_col = (args.bootstrap_group_col or "ground_truth").strip() or "ground_truth"
            self.bootstrap_max_per_class = int(args.bootstrap_max_per_class or 200)
        else:
            self.bootstrap_csv_path = None
            self.bootstrap_group_col = "ground_truth"
            self.bootstrap_max_per_class = 200

        self.single_retraining_issue = bool(args.single_retraining_issue)




def _link_block(perma: str, sentry_id: str, short: str) -> str:
    parts = []
    if short:
        parts.append(f"shortId={short}")
    if sentry_id:
        parts.append(f"id={sentry_id}")
    head = " ".join(parts) if parts else "Sentry"
    if perma:
        return f"- {head}: {perma}"
    return f"- {head}"


class Consumer(threading.Thread):
    """5-минутный тик: pull → match → Jira → save state."""

    def __init__(
        self,
        cfg: Config,
        registry: ClusterRegistry,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name="consumer", daemon=True)
        self.cfg = cfg
        self.registry = registry
        self.stop_event = stop_event
        self.iterations_done = 0
        self._sbert = None
        self._jira: Optional[JiraClient] = None
        self._api0 = ""
        self._project_id = 0
        self._rt_parent_resolved = False
        self._rt_parent_key: Optional[str] = None
        self._retraining_lock = threading.Lock()


    def _ensure_sbert(self):
        if self._sbert is not None:
            return self._sbert
        from sentence_transformers import SentenceTransformer

        log.info("Загрузка SBERT: %s", self.cfg.model_path)
        self._sbert = SentenceTransformer(str(self.cfg.model_path))
        return self._sbert

    def _ensure_jira(self) -> Optional[JiraClient]:
        if self.cfg.dry_run_jira:
            return None
        if self._jira is not None:
            return self._jira
        if not (self.cfg.jira_base and self.cfg.jira_email and self.cfg.jira_token and self.cfg.jira_project):
            log.error("Consumer: не заданы JIRA_BASE_URL/JIRA_EMAIL/JIRA_API_TOKEN/JIRA_PROJECT_KEY.")
            return None
        if not self.cfg.jira_ml_field:
            log.error("Consumer: не задан JIRA_ML_CLUSTER_FIELD (customfield_NNNNN).")
            return None
        self._jira = JiraClient(
            base_url=self.cfg.jira_base,
            email=self.cfg.jira_email,
            api_token=self.cfg.jira_token,
        )
        return self._jira

    def _fork_jira_client(self) -> Optional[JiraClient]:
        """Отдельная HTTP-сессия для параллельных воркеров (Session не thread-safe)."""
        if self.cfg.dry_run_jira:
            return None
        if not (self.cfg.jira_base and self.cfg.jira_email and self.cfg.jira_token and self.cfg.jira_project):
            return None
        if not self.cfg.jira_ml_field:
            return None
        return JiraClient(
            base_url=self.cfg.jira_base,
            email=self.cfg.jira_email,
            api_token=self.cfg.jira_token,
        )

    def _ensure_sentry_api(self) -> bool:
        if self._api0:
            return True
        if not (self.cfg.sentry_dsn and self.cfg.sentry_token and self.cfg.sentry_org):
            log.error("Consumer: нужны SENTRY_DSN, SENTRY_AUTH_TOKEN, SENTRY_ORG в .env.")
            return False
        self._api0, self._project_id = _parse_sentry_dsn(self.cfg.sentry_dsn)
        return True


    def _fetch_window(self) -> list[dict[str, Any]]:
        if not self._ensure_sentry_api():
            return []
        try:
            issues = fetch_recent(
                api0=self._api0,
                org=self.cfg.sentry_org,
                token=self.cfg.sentry_token,
                project_id=self._project_id,
                query=self.cfg.sentry_query,
                stats_period=self.cfg.stats_period,
                page_size=100,
                max_pages=self.cfg.sentry_max_pages,
            )
        except Exception:                
            log.exception("Consumer: Sentry fetch упал — пропускаем тик")
            return []
        log.info("Sentry окно %s: получено issues=%d (query=%s)", self.cfg.stats_period, len(issues), self.cfg.sentry_query)
        return issues

    def _embed(self, titles: list[str]) -> np.ndarray:
        if not titles:
            return np.zeros((0, 1), dtype=np.float32)
        cleaned = [clean_log_hybrid(t) for t in titles]
        model = self._ensure_sbert()
        emb = model.encode(
            cleaned,
            batch_size=self.cfg.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb.astype(np.float32)

    def _classify(
        self,
        fresh: list[dict[str, Any]],
        embs: np.ndarray,
    ) -> dict[str, dict[str, Any]]:
        """
        Возвращает словарь class_key → {issues, embeddings, is_new}.
        Группирует события одного тика: новые класс-ключи также сравниваются
        между собой, чтобы похожие логи в рамках одного окна попали в один класс.

        Сопоставление с регистром — одна матрица ``match_batch`` (N×K), затем
        для строк без попадания — прежняя логика «pending» внутри тика.
        """
        groups: dict[str, dict[str, Any]] = {}
        tick_new_keys: list[tuple[str, np.ndarray]] = []                              

        n = len(fresh)
        if n == 0:
            return {}

        em_arr = np.asarray(embs, dtype=np.float32)
        if int(em_arr.shape[0]) != n:
            raise ValueError("_classify: число эмбеддингов не совпадает с числом issues")

        hit_keys, hit_dists, near_keys, near_dists = self.registry.match_batch(
            em_arr, threshold=self.cfg.distance_threshold
        )

        for i, issue in enumerate(fresh):
            emb_row = em_arr[i]
            ck_hit = hit_keys[i] if i < len(hit_keys) else None
            if ck_hit is not None:
                grp = groups.setdefault(
                    ck_hit,
                    {
                        "issues": [],
                        "embs": [],
                        "is_new": False,
                        "match_distance": float(hit_dists[i]),
                    },
                )
                grp["issues"].append(issue)
                grp["embs"].append(emb_row)
                grp["match_distance"] = min(float(grp["match_distance"]), float(hit_dists[i]))
                continue

            matched_pending: Optional[str] = None
            for ck, seed_emb in tick_new_keys:
                sim = float(seed_emb @ emb_row)
                if (1.0 - sim) <= self.cfg.distance_threshold:
                    matched_pending = ck
                    break
            if matched_pending is not None:
                grp = groups[matched_pending]
                grp["issues"].append(issue)
                grp["embs"].append(emb_row)
                continue

            nk = str(near_keys[i]).strip() if i < len(near_keys) else ""
            nd = float(near_dists[i]) if i < len(near_dists) else None
            rec_n = self.registry.get(nk) if nk else None

            new_key = self.registry.next_class_key()
            tick_new_keys.append((new_key, emb_row))
            groups[new_key] = {
                "issues": [issue],
                "embs": [emb_row],
                "is_new": True,
                "match_distance": None,
                "nearest_class_key": nk if nk else None,
                "nearest_jira_key": rec_n.jira_key if rec_n else None,
                "nearest_distance": nd if nk and nd is not None else None,
            }

        return groups

    def _handle_group(
        self,
        class_key: str,
        group: dict[str, Any],
        client: Optional[JiraClient],
        *,
        max_issues_this_tick: int,
        active_cluster_index: Optional[dict[str, str]] = None,
    ) -> None:
        issues: list[dict[str, Any]] = group["issues"]
        embs: list[np.ndarray] = group["embs"]
        is_new: bool = group["is_new"]

        titles = [issue_title(i) for i in issues]
        pr_count, pr_rule = _priority_count_and_rule_score(issues, max_issues_this_tick=max_issues_this_tick)
        links = [
            _link_block(
                issue_permalink(i, org=self.cfg.sentry_org, api0=self._api0),
                str(i.get("id") or ""),
                str(i.get("shortId") or ""),
            )
            for i in issues
        ]

        if is_new:
            named = name_one(
                class_key=class_key,
                titles=titles,
                use_ollama=self.cfg.use_ollama,
            )
            priority = assign_priority_one(
                class_key=class_key,
                titles=titles,
                title_ru=_extract_title_ru(named.summary),
                description_ru=_extract_description_ru(named.description),
                use_ollama=self.cfg.use_ollama,
                count=pr_count,
                rule_score=pr_rule,
            )
            log.info(
                "Приоритет нового кластера %s: %s (jira=%s, source=%s)",
                class_key,
                priority.priority_band,
                priority.jira_priority,
                priority.source,
            )
            body_parts = [
                named.description,
                "",
                f"*Приоритет:* {priority.priority_band} ({priority.jira_priority}) — {priority.rationale_ru}",
                "",
                "Sentry-events (за последнее окно):",
                *links,
            ]
            description = "\n".join(body_parts)
            if self.cfg.dry_run_jira or client is None:
                log.info(
                    "[dry-run-jira] CREATE class=%s summary=%s naming_source=%s issues=%d priority=%s",
                    class_key,
                    named.summary[:80],
                    named.source,
                    len(issues),
                    priority.jira_priority,
                )
                jira_key = f"DRY-{class_key}"
            else:
                jira_key = create_issue_with_ml_key(
                    client,
                    project_key=self.cfg.jira_project,
                    summary=named.summary,
                    description_text=description,
                    ml_key=class_key,
                    field_id=self.cfg.jira_ml_field,
                    issue_type_name=self.cfg.jira_issue_type,
                    priority_name=priority.jira_priority,
                    labels=self.cfg.jira_labels,
                )
                log.info(
                    "Создано в Jira: %s (class=%s, naming=%s, issues=%d, priority=%s)",
                    jira_key,
                    class_key,
                    named.source,
                    len(issues),
                    priority.jira_priority,
                )
            if self.cfg.retraining_sync and client is not None and not self.cfg.dry_run_jira:
                rt_parent = self._get_retraining_parent_key(client)
                if rt_parent:
                    log.info(
                        "Задача дообучения «%s»: %s (для нового кластера %s)",
                        self.cfg.retraining_summary,
                        rt_parent,
                        class_key,
                    )
            self.registry.register(
                class_key=class_key,
                jira_key=jira_key,
                embedding=embs[0],
            )
            for em in embs[1:]:
                self.registry.update_centroid(class_key, em)
            self._notify_retraining_parent(
                client,
                cluster_jira_key=jira_key,
                class_key=class_key,
                sample_title=(titles[0] if titles else "")[:800],
                sample_issue=(issues[0] if issues else None),
                nearest_class_key=group.get("nearest_class_key"),
                nearest_jira_key=group.get("nearest_jira_key"),
                nearest_distance=group.get("nearest_distance"),
                priority=priority,
                cluster_title_ru=_extract_title_ru(named.summary),
            )
            return

        rec = self.registry.get(class_key)
        if rec is None:
            log.error("Регистр потерял класс %s — пропуск группы", class_key)
            return
        jira_key = rec.jira_key
        match_dist = group.get("match_distance")
        dist_str = "?" if match_dist is None else f"{float(match_dist):.4f}"
        comment_lines = [
            f"Новые Sentry-events для ML-кластера {class_key} (cos_dist≈{dist_str}):",
            *links,
        ]
        comment = "\n".join(comment_lines)
        statuses = self.cfg.cluster_issue_active_statuses

        if statuses:
            if self.cfg.dry_run_jira or client is None:
                log.info(
                    "[dry-run-jira] EXISTING_CLUSTER class=%s registry_jira=%s statuses=%r append-or-create",
                    class_key,
                    jira_key,
                    statuses,
                )
            else:
                try:
                    active_key: Optional[str] = None
                    if active_cluster_index:
                        active_key = active_cluster_index.get(class_key)
                    if not active_key:
                        active_key = search_issue_by_ml_key_in_statuses(
                            client,
                            project_key=self.cfg.jira_project,
                            field_id=self.cfg.jira_ml_field,
                            ml_key=class_key,
                            status_names=statuses,
                        )
                    if active_key:
                        append_plain_to_issue_description(client, active_key, "\n\n" + comment)
                        try:
                            ensure_ml_cluster_trace_labels(client, active_key, class_key)
                        except Exception as lbl_exc:                
                            log.warning(
                                "Jira: не удалось выставить метку cluster на %s: %s",
                                active_key,
                                lbl_exc,
                            )
                        if active_key != rec.jira_key:
                            self.registry.set_jira_key(class_key, active_key)
                        log.info(
                            "Дописано в описание %s (class=%s, dist=%s, issues=%d)",
                            active_key,
                            class_key,
                            dist_str,
                            len(issues),
                        )
                    else:
                        named = name_one(
                            class_key=class_key,
                            titles=titles,
                            use_ollama=self.cfg.use_ollama,
                        )
                        priority = assign_priority_one(
                            class_key=class_key,
                            titles=titles,
                            title_ru=_extract_title_ru(named.summary),
                            description_ru=_extract_description_ru(named.description),
                            use_ollama=self.cfg.use_ollama,
                            count=pr_count,
                            rule_score=pr_rule,
                        )
                        body_parts = [
                            named.description,
                            "",
                            f"*Приоритет:* {priority.priority_band} ({priority.jira_priority}) — {priority.rationale_ru}",
                            "",
                            "Sentry-events (за последнее окно):",
                            *links,
                            "",
                            f"_Задача создана повторно: в статусах {statuses!r} не было открытой задачи с ML Cluster Key._",
                        ]
                        description = "\n".join(body_parts)
                        new_key = create_issue_with_ml_key(
                            client,
                            project_key=self.cfg.jira_project,
                            summary=named.summary,
                            description_text=description,
                            ml_key=class_key,
                            field_id=self.cfg.jira_ml_field,
                            issue_type_name=self.cfg.jira_issue_type,
                            priority_name=priority.jira_priority,
                            labels=self.cfg.jira_labels,
                        )
                        self.registry.set_jira_key(class_key, new_key)
                        log.info(
                            "Создана новая Jira-задача %s (нет активной по кластеру %s, issues=%d)",
                            new_key,
                            class_key,
                            len(issues),
                        )
                except Exception:                
                    log.exception("Jira: ошибка при обработке существующего кластера %s", class_key)
        else:
            if self.cfg.dry_run_jira or client is None:
                log.info(
                    "[dry-run-jira] APPEND class=%s jira=%s issues=%d dist=%s",
                    class_key,
                    jira_key,
                    len(issues),
                    dist_str,
                )
            else:
                try:
                    target_key = jira_key
                    if not target_key:
                        named = name_one(
                            class_key=class_key,
                            titles=titles,
                            use_ollama=self.cfg.use_ollama,
                        )
                        priority = assign_priority_one(
                            class_key=class_key,
                            titles=titles,
                            title_ru=_extract_title_ru(named.summary),
                            description_ru=_extract_description_ru(named.description),
                            use_ollama=self.cfg.use_ollama,
                            count=pr_count,
                            rule_score=pr_rule,
                        )
                        body_parts = [
                            named.description,
                            "",
                            f"*Приоритет:* {priority.priority_band} ({priority.jira_priority}) — {priority.rationale_ru}",
                            "",
                            "Sentry-events (накопительно):",
                            *links,
                        ]
                        description = "\n".join(body_parts)
                        target_key = create_issue_with_ml_key(
                            client,
                            project_key=self.cfg.jira_project,
                            summary=named.summary,
                            description_text=description,
                            ml_key=class_key,
                            field_id=self.cfg.jira_ml_field,
                            issue_type_name=self.cfg.jira_issue_type,
                            priority_name=priority.jira_priority,
                            labels=self.cfg.jira_labels,
                        )
                        self.registry.set_jira_key(class_key, target_key)
                        log.info("Создана Jira-задача для bootstrap-класса %s → %s", class_key, target_key)
                    append_plain_to_issue_description(client, target_key, "\n\n" + comment)
                    try:
                        ensure_ml_cluster_trace_labels(client, target_key, class_key)
                    except Exception as lbl_exc:                
                        log.warning(
                            "Jira: не удалось выставить метку cluster на %s: %s",
                            target_key,
                            lbl_exc,
                        )
                    log.info(
                        "Дописано в описание %s (class=%s, dist=%s, issues=%d)",
                        target_key,
                        class_key,
                        dist_str,
                        len(issues),
                    )
                except Exception:                
                    log.exception("Не удалось дописать в описание %s", jira_key or "(empty)")
        for em in embs:
            self.registry.update_centroid(class_key, em)

    def _get_retraining_parent_key(self, client: JiraClient) -> Optional[str]:
        with self._retraining_lock:
            if self._rt_parent_resolved:
                return self._rt_parent_key
            self._rt_parent_resolved = True
            try:
                if self.cfg.single_retraining_issue:
                    self._rt_parent_key = ensure_single_retraining_parent_issue(
                        client,
                        project_key=self.cfg.jira_project,
                        summary_text=self.cfg.retraining_summary,
                        issue_type_name=self.cfg.jira_issue_type,
                        labels=self.cfg.jira_labels,
                    )
                else:
                    self._rt_parent_key = ensure_retraining_parent_issue(
                        client,
                        project_key=self.cfg.jira_project,
                        summary_text=self.cfg.retraining_summary,
                        active_status_names=self.cfg.retraining_statuses,
                        issue_type_name=self.cfg.jira_issue_type,
                        labels=self.cfg.jira_labels,
                    )
            except Exception:                
                log.exception("Задача «%s»: не удалось найти или создать", self.cfg.retraining_summary)
                self._rt_parent_key = None
            return self._rt_parent_key

    def _notify_retraining_parent(
        self,
        client: Optional[JiraClient],
        *,
        cluster_jira_key: str,
        class_key: str,
        sample_title: str,
        sample_issue: Optional[dict[str, Any]] = None,
        nearest_class_key: Optional[str] = None,
        nearest_jira_key: Optional[str] = None,
        nearest_distance: Optional[float] = None,
        priority: Optional[PriorityDecision] = None,
        cluster_title_ru: str = "",
    ) -> None:
        if not self.cfg.retraining_sync:
            return

        text = self._format_retraining_comment(
            cluster_jira_key=cluster_jira_key,
            class_key=class_key,
            sample_title=sample_title,
            sample_issue=sample_issue,
            nearest_class_key=nearest_class_key,
            nearest_jira_key=nearest_jira_key,
            nearest_distance=nearest_distance,
            priority=priority,
            cluster_title_ru=cluster_title_ru,
        )

        if self.cfg.dry_run_jira or client is None:
            log.info(
                "[dry-run-jira] Задача дообучения: добавить бы запись о новом кластере %s (%s)\n%s",
                cluster_jira_key,
                class_key,
                text,
            )
            return
        if str(cluster_jira_key).startswith("DRY-"):
            return
        parent = self._get_retraining_parent_key(client)
        if not parent:
            return
        try:
            append_plain_to_issue_description(client, parent, "\n\n" + text)
            log.info(
                "Задача дообучения %s: дописано в описание о кластере %s "
                "(nearest=%s dist=%s priority=%s)",
                parent,
                cluster_jira_key,
                nearest_class_key,
                "?" if nearest_distance is None else f"{nearest_distance:.4f}",
                (priority.priority_band if priority else "?"),
            )
        except Exception:                
            log.exception("Не удалось дописать в описание задачу дообучения %s", parent)

    def _format_retraining_comment(
        self,
        *,
        cluster_jira_key: str,
        class_key: str,
        sample_title: str,
        sample_issue: Optional[dict[str, Any]],
        nearest_class_key: Optional[str],
        nearest_jira_key: Optional[str],
        nearest_distance: Optional[float],
        priority: Optional[PriorityDecision],
        cluster_title_ru: str,
    ) -> str:
        """Структурированный комментарий в задачу «Дообучение модели».

        Содержит всё, что нужно для ручного решения «как дообучать»: оригинальный
        лог, новый class_key/jira_key, ближайший существующий кластер с
        расстоянием выше порога, и присвоенный приоритет.
        """
        threshold = self.cfg.distance_threshold
        nearest_block: list[str]
        if nearest_class_key:
            dist_str = "?" if nearest_distance is None else f"{nearest_distance:.4f}"
            margin = (
                ""
                if nearest_distance is None
                else f" (порог {threshold:.2f}, превышение на {nearest_distance - threshold:+.4f})"
            )
            nearest_block = [
                "Ближайший существующий кластер (НЕ прошёл порог):",
                f"- ML Cluster Key: {nearest_class_key}",
                f"- Jira кластера: {nearest_jira_key or '—'}",
                f"- cos_distance: {dist_str}{margin}",
            ]
        else:
            nearest_block = [
                "Ближайший существующий кластер: нет (это первый кластер в реестре).",
            ]

        if priority is not None:
            priority_block = [
                f"- Приоритет: {priority.priority_band} ({priority.jira_priority}) [{priority.source}]",
                f"- Обоснование: {priority.rationale_ru}",
            ]
        else:
            priority_block = ["- Приоритет: (не определён)"]

        sentry_short = ""
        sentry_id = ""
        sentry_link = ""
        if sample_issue is not None:
            sentry_short = str(sample_issue.get("shortId") or "")
            sentry_id = str(sample_issue.get("id") or "")
            sentry_link = issue_permalink(sample_issue, org=self.cfg.sentry_org, api0=self._api0)

        sentry_block = ["Оригинальный Sentry-event:"]
        if sentry_short or sentry_id:
            sentry_block.append(f"- shortId={sentry_short or '—'} id={sentry_id or '—'}")
        if sentry_link:
            sentry_block.append(f"- ссылка: {sentry_link}")

        title_truncated = (sample_title or "").strip()
        if len(title_truncated) > 1500:
            title_truncated = title_truncated[:1500] + "…"
        sentry_block.append("- текст лога:")
        sentry_block.append(f"    {title_truncated}")

        lines: list[str] = [
            "Новый ML-кластер — кандидат на дообучение модели.",
            "",
            "Новый кластер:",
            f"- ML Cluster Key: {class_key}"
            + (f" — {cluster_title_ru}" if cluster_title_ru else ""),
            f"- Jira кластера: {cluster_jira_key}",
            *priority_block,
            "",
            *nearest_block,
            "",
            *sentry_block,
            "",
            "Подсказка для дообучения: пара (этот лог, ближайший кластер) — "
            "хороший кандидат либо на расширение размеченных примеров ближайшего "
            "класса (если по смыслу совпадает), либо на ввод нового класса в "
            "тренировочный набор (если действительно отдельная тематика).",
        ]
        return "\n".join(lines)

    def tick(self) -> None:
        self._rt_parent_resolved = False
        self._rt_parent_key = None
        t_pipeline0 = time.perf_counter()
        issues = self._fetch_window()
        self.registry.set_last_pulled_at()
        if not issues:
            self.registry.save()
            log.info(
                "PIPELINE_TIMING pipeline_sentry_fetch_through_jira_sec=%.3f (issues=0, без Jira)",
                time.perf_counter() - t_pipeline0,
            )
            return
        fresh = [i for i in issues if not self.registry.is_seen(str(i.get("id") or ""))]
        if not fresh:
            log.info("Все %d issues уже видели — нечего обрабатывать.", len(issues))
            self.registry.save()
            log.info(
                "PIPELINE_TIMING pipeline_sentry_fetch_through_jira_sec=%.3f (issues=%d, fresh=0, без Jira)",
                time.perf_counter() - t_pipeline0,
                len(issues),
            )
            return

        titles = [issue_title(i) for i in fresh]
        embs = self._embed(titles)
        if embs.shape[0] != len(fresh):
            log.error("Embed/issues mismatch: %d vs %d — пропуск тика", embs.shape[0], len(fresh))
            log.info(
                "PIPELINE_TIMING pipeline_sentry_fetch_through_jira_sec=%.3f (embed mismatch, без Jira)",
                time.perf_counter() - t_pipeline0,
            )
            return

        groups = self._classify(fresh, embs)
        log.info("Группировка тика: классов=%d (новых=%d, существующих=%d)",
                 len(groups),
                 sum(1 for g in groups.values() if g["is_new"]),
                 sum(1 for g in groups.values() if not g["is_new"]))
        max_issues_this_tick = max((len(g["issues"]) for g in groups.values()), default=1)
        jw = max(1, int(self.cfg.jira_workers))
        items = list(groups.items())
        jira_index: Optional[dict[str, str]] = None
        st_list = self.cfg.cluster_issue_active_statuses
        if st_list:
            idx_client = self._ensure_jira()
            if idx_client is not None:
                try:
                    jira_index = build_active_cluster_issue_index(
                        idx_client,
                        project_key=self.cfg.jira_project,
                        field_id=self.cfg.jira_ml_field,
                        allowed_status_names=st_list,
                        retraining_summary=(self.cfg.retraining_summary or "").strip(),
                    )
                    log.info(
                        "Jira: индекс активных задач по ML-ключу (%r) — %d кластеров",
                        st_list,
                        len(jira_index),
                    )
                except Exception:                
                    log.exception(
                        "Jira: не удалось построить индекс активных кластеров — только поиск по кластеру"
                    )
                    jira_index = None
        if jw <= 1:
            client = self._ensure_jira()
            for class_key, group in items:
                try:
                    self._handle_group(
                        class_key,
                        group,
                        client,
                        max_issues_this_tick=max_issues_this_tick,
                        active_cluster_index=jira_index,
                    )
                except Exception:                
                    log.exception("Ошибка обработки группы class_key=%s", class_key)
        else:
            def run_one(kv: tuple[str, dict[str, Any]]) -> None:
                class_key, group = kv
                jc = self._fork_jira_client()
                self._handle_group(
                    class_key,
                    group,
                    jc,
                    max_issues_this_tick=max_issues_this_tick,
                    active_cluster_index=jira_index,
                )

            run_pool(items, run_one, max_workers=jw)

        log.info(
            "PIPELINE_TIMING pipeline_sentry_fetch_through_jira_sec=%.3f issues_window=%d fresh=%d groups=%d",
            time.perf_counter() - t_pipeline0,
            len(issues),
            len(fresh),
            len(groups),
        )

        self.registry.mark_seen(str(i.get("id") or "") for i in fresh)
        self.registry.save()

    def run(self) -> None:
        first = True
        while True:
            if first:
                first = False
            else:
                if self.stop_event.wait(self.cfg.pull_every):
                    return
            try:
                self.tick()
            except Exception:                
                log.exception("Consumer: ошибка в tick (продолжаем)")
            self.iterations_done += 1
            if self.cfg.iterations is not None and self.iterations_done >= self.cfg.iterations:
                log.info("Consumer: достигнут лимит итераций (%d) — остановка.", self.cfg.iterations)
                self.stop_event.set()
                return




def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m integrations.ml_cluster_loop",
        description="Sentry → SBERT → Jira: только забор логов из Sentry, кластеры, дедуп, дообучение (Jira).",
    )
    p.add_argument("--pull-every", type=int, default=300, help="Период опроса Sentry, секунды.")
    p.add_argument("--sentry-stats-period", type=str, default="5m", help="Sentry statsPeriod (5m/15m/1h/...).")
    p.add_argument(
        "--sentry-max-pages",
        type=int,
        default=60,
        help="Макс. страниц Sentry issues API на тик (по 100 записей). Env: ML_CLUSTER_SENTRY_MAX_PAGES.",
    )
    p.add_argument("--query", type=str, default="", help="Sentry issue search query (default: vk_purpose:<tag>).")
    p.add_argument("--purpose-tag", type=str, default="", help="Значение тега vk_purpose (default: ml_cluster).")
    p.add_argument(
        "--no-sentry-level-filter",
        action="store_true",
        help="Не добавлять к query суффикс level:[warning error fatal] (см. ML_CLUSTER_SENTRY_NO_LEVEL_FILTER).",
    )
    p.add_argument(
        "--sentry-levels",
        type=str,
        default="",
        help="Список уровней через запятую для суффикса query (fatal,error,...); "
        "иначе env ML_CLUSTER_SENTRY_LEVELS или дефолт warning,error,fatal.",
    )
    p.add_argument("--model", type=str, default="models/sbert_finetuned_v5")
    p.add_argument("--distance-threshold", type=float, default=None)
    p.add_argument("--state-dir", type=str, default="")
    p.add_argument("--iterations", type=int, default=None, help="Сколько consumer-тиков сделать (None = бесконечно).")
    p.add_argument(
        "--no-pull",
        action="store_true",
        help="Не запускать consumer (только для отладки конфигурации без Sentry).",
    )
    p.add_argument(
        "--jira-workers",
        type=int,
        default=4,
        help="Параллельная обработка групп в Jira (отдельный HTTP-клиент на воркер). По умолчанию 4. "
        "Переопределение: env ML_CLUSTER_JIRA_WORKERS.",
    )
    p.add_argument("--batch-size", type=int, default=64, help="Размер батча для SentenceTransformer.encode.")
    p.add_argument("--dry-run-jira", action="store_true", help="Не делать реальных Jira-вызовов.")
    p.add_argument(
        "--no-retraining-sync",
        action="store_true",
        help="Не вести задачу «Дообучение модели» (комментарии о новых кластерах).",
    )
    p.add_argument("--no-ollama", action="store_true", help="Отключить LLM-имя кластера (всегда fallback).")
    p.add_argument(
        "--cluster-active-statuses",
        type=str,
        default="",
        help="Статусы Jira через запятую, в которых ищем существующую задачу кластера перед дописыванием "
        "(иначе создаём новую). По умолчанию: «К выполнению,В работе». Переопределение: этот флаг или "
        "env ML_CLUSTER_CLUSTER_ACTIVE_STATUSES.",
    )
    p.add_argument(
        "--jira-extra-labels",
        type=str,
        default="",
        help="Дополнительные метки Jira через запятую (добавляются к JIRA_LABELS).",
    )
    p.add_argument(
        "--run-seconds",
        type=int,
        default=None,
        help="Завершить процесс через N секунд (SIGINT-логика через stop_event).",
    )
    p.add_argument(
        "--bootstrap-csv",
        type=str,
        default="",
        help="CSV для bootstrap реестра (напр. data/hybrid_signature_benchmarks/hybrid_logs_5000.csv). "
        "Если state.json пустой — создадим начальные центроиды по группам.",
    )
    p.add_argument(
        "--bootstrap-group-col",
        type=str,
        default="ground_truth",
        help="Колонка для группировки bootstrap (по умолчанию ground_truth).",
    )
    p.add_argument(
        "--bootstrap-max-per-class",
        type=int,
        default=200,
        help="Максимум примеров на класс при bootstrap (ускорение).",
    )
    p.add_argument(
        "--single-retraining-issue",
        action="store_true",
        help="Демо: задача «Дообучение модели» должна быть единственной (по summary, без фильтра по статусам).",
    )
    p.add_argument(
        "-v", "--verbose", action="count", default=0,
        help="Повышение verbosity логов (-v = INFO, -vv = DEBUG).",
    )
    return p.parse_args()


def _setup_logging(verbose: int) -> None:
    level = logging.WARNING
    if verbose >= 2:
        level = logging.DEBUG
    elif verbose >= 1:
        level = logging.INFO
    else:
        level = logging.INFO                                                 
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    args = _parse_args()
    _setup_logging(args.verbose)
    _load_dotenv()
    cfg = Config(args)

    log.info("Конфигурация:")
    log.info("  pull_every=%ds, stats_period=%s", cfg.pull_every, cfg.stats_period)
    log.info("  model=%s threshold=%.3f", cfg.model_path, cfg.distance_threshold)
    log.info("  state=%s", cfg.state_path)
    log.info("  jira_project=%s ml_field=%s issue_type=%s", cfg.jira_project, cfg.jira_ml_field, cfg.jira_issue_type)
    log.info("  sentry_org=%s purpose_tag=%s", cfg.sentry_org, cfg.purpose_tag)
    log.info(
        "  sentry_query=%r sentry_no_level_filter=%s sentry_level_suffix=%r",
        cfg.sentry_query,
        cfg.sentry_no_level_filter,
        getattr(cfg, "sentry_level_suffix", ""),
    )
    log.info(
        "  retraining_sync=%s retraining_summary=%r statuses=%s",
        cfg.retraining_sync,
        cfg.retraining_summary,
        cfg.retraining_statuses,
    )
    log.info("  dry_run_jira=%s no_pull=%s use_ollama=%s", cfg.dry_run_jira, cfg.no_pull, cfg.use_ollama)
    log.info("  jira_workers=%s batch_size=%s", cfg.jira_workers, cfg.batch_size)
    log.info("  cluster_issue_active_statuses=%s", cfg.cluster_issue_active_statuses)

    if cfg.no_pull:
        raise SystemExit("Запуск без смысла: передан --no-pull (consumer отключён). Уберите флаг.")

    _ensure_state_from_baseline(cfg.state_path)

    registry = ClusterRegistry(
        state_path=cfg.state_path,
        default_threshold=cfg.distance_threshold,
    )
    registry.load()

    if cfg.bootstrap_csv_path is not None:
        try:
            if len(registry.classes()) == 0:
                if not cfg.bootstrap_csv_path.is_file():
                    raise SystemExit(f"Нет bootstrap CSV: {cfg.bootstrap_csv_path}")
                dfb = pd.read_csv(cfg.bootstrap_csv_path, encoding="utf-8-sig").fillna("")
                if "title" not in dfb.columns or cfg.bootstrap_group_col not in dfb.columns:
                    raise SystemExit(
                        f"В bootstrap CSV нужны колонки title и {cfg.bootstrap_group_col}: {cfg.bootstrap_csv_path}"
                    )

                from sentence_transformers import SentenceTransformer

                log.info("Bootstrap: загрузка SBERT для центроидов: %s", cfg.model_path)
                model = SentenceTransformer(str(cfg.model_path))

                groups: dict[str, list[str]] = {}
                max_k = max(1, int(cfg.bootstrap_max_per_class))
                for _, row in dfb.iterrows():
                    k = str(row.get(cfg.bootstrap_group_col, "")).strip()
                    t = str(row.get("title", "")).strip()
                    if not k or not t:
                        continue
                    lst = groups.setdefault(k, [])
                    if len(lst) < max_k:
                        lst.append(clean_log_hybrid(t))

                if not groups:
                    raise SystemExit("Bootstrap: не удалось собрать ни одной группы из CSV.")

                keys = sorted(groups.keys())
                log.info(
                    "Bootstrap: классов=%d (group_col=%s, max_per_class=%d)",
                    len(keys),
                    cfg.bootstrap_group_col,
                    max_k,
                )

                for k in keys:
                    titles_k = groups[k]
                    emb = model.encode(
                        titles_k,
                        batch_size=cfg.batch_size,
                        show_progress_bar=False,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                    ).astype(np.float32)
                    centroid = emb.mean(axis=0)
                    n = float(np.linalg.norm(centroid))
                    if n > 0:
                        centroid = centroid / n
                    registry.register(class_key=k, jira_key="", embedding=centroid)
                    for e in emb[1:]:
                        registry.update_centroid(k, e)

                registry.save()
                log.info("Bootstrap: сохранён state с начальными центроидами: %s", cfg.state_path)
        except Exception:                
            log.exception("Bootstrap: ошибка, продолжаем без bootstrap")

    stop_event = threading.Event()

    def _on_signal(signum, _frame):
        log.warning("Получен сигнал %s — останавливаемся…", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except (AttributeError, ValueError):
        pass

    consumer = Consumer(cfg, registry, stop_event)
    consumer.start()

    run_start = time.monotonic()
    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=1.0)
            if args.run_seconds is not None and time.monotonic() - run_start >= float(args.run_seconds):
                log.info("Достигнут лимит --run-seconds=%d — останавливаемся.", int(args.run_seconds))
                stop_event.set()
                break
            if not consumer.is_alive() and cfg.iterations is not None:
                break
    finally:
        stop_event.set()
        consumer.join(timeout=30.0)
        try:
            registry.save()
        except Exception:                
            log.exception("Не удалось сохранить state перед выходом")
        log.info("Consumer: тиков выполнено = %d", consumer.iterations_done)
        log.info("Завершено: %s", _utc_now_iso())


if __name__ == "__main__":
    main()
