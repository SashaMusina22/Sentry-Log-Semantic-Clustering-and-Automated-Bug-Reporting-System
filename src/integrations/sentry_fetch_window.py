"""
Sentry: получить issues за короткое окно (по умолчанию 5 минут).

Тонкая обёртка над Sentry REST API: короткое ``statsPeriod`` и пагинация по cursor.
Только для ``ml_cluster_loop``.

Sentry статус-период в формате суффиксов: `m`, `h`, `d`. Минимум — 1 минута (`1m`).
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import requests

log = logging.getLogger(__name__)


def _next_cursor(link_header: str) -> Optional[str]:
    """Парсит rel=\"next\"; results=\"true\" cursor из Link-заголовка Sentry."""
    if not link_header:
        return None
    parts = [p.strip() for p in link_header.split(",")]
    for part in parts:
        if 'rel="next"' not in part:
            continue
        if 'results="false"' in part:
            return None
        if not part.startswith("<"):
            continue
        url_end = part.find(">")
        if url_end <= 0:
            continue
        url = part[1:url_end]
        qs = parse_qs(urlparse(url).query)
        cur = qs.get("cursor")
        if cur:
            return cur[0]
    return None


def fetch_recent(
    *,
    api0: str,
    org: str,
    token: str,
    project_id: int,
    query: str,
    stats_period: str = "5m",
    page_size: int = 100,
    max_pages: int = 5,
    sort: str = "new",
    request_timeout_sec: float = 120.0,
) -> list[dict[str, Any]]:
    """
    Вернуть список Sentry issues, поднявшихся за окно `stats_period`.

    Параметр `stats_period` совпадает с UI Sentry: `5m`, `15m`, `1h`, `1d`.
    Возвращаются «сырые» dict'ы от API (поля `id`, `shortId`, `title`,
    `lastSeen`, `permalink`, `metadata`, ...).

    Sentry по умолчанию добавляет is:unresolved, если в query нет фильтра по статусу.
    При необходимости включите resolved в query явно.
    """
    url = f"{api0.rstrip('/')}/organizations/{org}/issues/"
    headers = {"Authorization": f"Bearer {token}"}
    base_params: list[tuple[str, str]] = [
        ("query", query),
        ("limit", str(max(1, min(page_size, 100)))),
        ("statsPeriod", stats_period),
        ("sort", sort),
        ("project", str(project_id)),
    ]

    issues: list[dict[str, Any]] = []
    cursor: Optional[str] = None

    for page in range(max_pages):
        params = list(base_params)
        if cursor:
            params.append(("cursor", cursor))
        r = requests.get(url, headers=headers, params=params, timeout=float(request_timeout_sec))
        if r.status_code != 200:
            print(
                f"Sentry API {r.status_code} (page={page}): {r.text[:500]}",
                file=sys.stderr,
            )
            r.raise_for_status()
        data = r.json()
        if not isinstance(data, list):
            raise RuntimeError(f"Неожиданный ответ Sentry: {type(data).__name__}")
        issues.extend(data)
        cursor = _next_cursor(r.headers.get("Link", "") or "")
        if not cursor or not data:
            break

    return issues


def issue_title(issue: dict[str, Any]) -> str:
    """Логи у нас приходят строкой в `title`. Запасной путь — `metadata.value/title/message`."""
    t = (issue.get("title") or "").strip()
    if t:
        return t
    meta = issue.get("metadata") or {}
    return (
        (meta.get("value") or meta.get("title") or meta.get("message") or "").strip()
        or "(empty sentry issue title)"
    )


def issue_permalink(issue: dict[str, Any], *, org: str, api0: str) -> str:
    """Ссылка на issue в веб-UI Sentry (предпочитаем `permalink` из ответа)."""
    link = (issue.get("permalink") or "").strip()
    if link:
        return link
    iid = issue.get("id")
    if not iid:
        return ""
    base = "https://sentry.io"
    if "de.sentry.io" in api0:
        base = "https://de.sentry.io"
    elif "us.sentry.io" in api0:
        base = "https://us.sentry.io"
    return f"{base}/organizations/{org}/issues/{iid}/"
