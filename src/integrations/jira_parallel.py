"""
Параллельная обработка с отдельным JiraClient на задачу.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional, TypeVar

from integrations.jira_client import JiraClient

log = logging.getLogger(__name__)

T = TypeVar("T")


def new_jira_client(*, base_url: str, email: str, api_token: str) -> JiraClient:
    """Новая HTTP-сессия к Jira (для вызова из воркера пула)."""
    return JiraClient(
        base_url=base_url.rstrip("/"),
        email=email,
        api_token=api_token,
    )


def run_pool(
    items: list[T],
    worker: Callable[[T], None],
    *,
    max_workers: int,
    cap: int = 64,
) -> None:
    jw = max(1, min(int(max_workers), int(cap)))
    if jw <= 1:
        for it in items:
            worker(it)
        return

    with ThreadPoolExecutor(max_workers=jw) as ex:
        futs = {ex.submit(worker, it): it for it in items}
        for fut in as_completed(futs):
            ck = futs[fut]
            try:
                fut.result()
            except Exception:                
                log.exception("Ошибка в параллельном воркере, item=%r", ck)


def run_pool_with_jira_client_factory(
    items: list[T],
    worker: Callable[[Optional[JiraClient], T], None],
    *,
    client_factory: Callable[[], Optional[JiraClient]],
    max_workers: int,
    cap: int = 64,
) -> None:

    def _one(it: T) -> None:
        worker(client_factory(), it)

    run_pool(items, _one, max_workers=max_workers, cap=cap)
