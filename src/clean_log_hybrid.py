"""Нормализация гибридных логов."""

from __future__ import annotations

import re
from typing import Iterable, List

__all__ = ["clean_log_hybrid", "clean_logs_hybrid"]

_RE_TIMESTAMP_BRACKETED = re.compile(r"\[\d{4}-\d{2}-\d{2}[^\]]*\]")
_RE_TIMESTAMP_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z?")
_RE_TRACE_TOKEN = re.compile(r"TRACE:\S+\s*\|\s*", flags=re.I)

_RE_EVENT_ID = re.compile(
    r'event_id["\']?\s*[:=]\s*["\']?[a-f0-9]{32}["\']?', flags=re.I
)
_RE_TRACE_ID = re.compile(
    r'trace_id["\']?\s*[:=]\s*["\']?[a-f0-9]{16,32}["\']?', flags=re.I
)
_RE_SPAN_ID = re.compile(
    r'span_id["\']?\s*[:=]\s*["\']?[a-f0-9]{16}["\']?', flags=re.I
)

_RE_IPV4 = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
_RE_LONG_HEX = re.compile(r"\b[a-f0-9]{8,}\b", flags=re.I)
_RE_LONG_INT = re.compile(r"\b\d{10,}\b")
_RE_HEX_ADDR = re.compile(r"0x[a-f0-9]+", flags=re.I)

_RE_USER_ID = re.compile(
    r'user[_\s]*id["\']?\s*[:=]\s*["\']?[a-f0-9\-]+', flags=re.I
)
_RE_SESSION_ID = re.compile(
    r'session[_\s]*id["\']?\s*[:=]\s*["\']?[a-f0-9\-]+', flags=re.I
)

_SIGNATURE_SUFFIX_RE = re.compile(
    r"""
    \s\|\s
    (?P<exc_type>[A-Za-z_][\w\.]*)
    \s+at\s+
    (?P<path>[\w./\-]+\.(?:py|java|go|js|ts|rb|kt|scala|cs|php))
    :
    (?P<func>[\w<>$\-]+)
    :
    (?P<line>\d+)
    \s*$
    """,
    flags=re.X,
)


def _strip_signature_suffix(text: str) -> tuple[str, str | None]:
    """
    Отделяет хвост `| <Type> at <file.ext>:<func>:<line>` от тела сообщения.

    Возвращает (body_без_хвоста, "сигнатура в каноничной форме" | None).
    Если хвоста нет, второй элемент None и body == text.
    """
    m = _SIGNATURE_SUFFIX_RE.search(text)
    if not m:
        return text, None
    body = text[: m.start()]
    sig = (
        f"{m.group('exc_type')} at "
        f"{m.group('path')}:{m.group('func')}:{m.group('line')}"
    )
    return body, sig


def _scrub_noise(text: str) -> str:
    """
    Удаляет шумные токены из произвольного куска лога (без хвоста сигнатуры).
    Возвращает строку без нижнего регистра и без коллапса пробелов —
    финальная нормализация делается в `clean_log_hybrid`.
    """
    text = _RE_TIMESTAMP_BRACKETED.sub("", text)
    text = _RE_TIMESTAMP_ISO.sub("", text)
    text = _RE_TRACE_TOKEN.sub("", text)
    text = _RE_EVENT_ID.sub("", text)
    text = _RE_TRACE_ID.sub("", text)
    text = _RE_SPAN_ID.sub("", text)
    text = _RE_IPV4.sub("[IP]", text)
    text = _RE_HEX_ADDR.sub("[HEX]", text)
    text = _RE_LONG_INT.sub("[ID]", text)
    text = _RE_LONG_HEX.sub("[HASH]", text)
    text = _RE_USER_ID.sub("[USER_ID]", text)
    text = _RE_SESSION_ID.sub("[SESSION_ID]", text)
    return text


def clean_log_hybrid(text: object) -> str:
    """
    Каноническая очистка строк гибридного бенчмарка.

    Хвост вида `| <ExcType> at <file.ext>:<func>:<line>` сохраняется как
    `| <exctype> at <file.ext>:<func>:<line>` (только нижний регистр и
    нормализация пробелов). Тело сообщения и все «обычные» шумовые токены
    чистятся: таймстампы, TRACE, ID, IP, длинные хеши/числа, hex-указатели.
    """
    if not isinstance(text, str):
        return ""

    body, sig_tail = _strip_signature_suffix(text)
    body = _scrub_noise(body)

    if sig_tail is not None:
        joined = f"{body} | {sig_tail}"
    else:
        joined = body

    joined = joined.lower().strip()
    joined = re.sub(r"\s+", " ", joined)
    return joined


def clean_logs_hybrid(texts: Iterable[object]) -> List[str]:
    """Векторный helper. Возвращает list[str] той же длины."""
    return [clean_log_hybrid(t) for t in texts]


if __name__ == "__main__":
    samples = [
        "[2026-05-12 03:57:44] TRACE:b79a2651 | Connection refused (errno=111) "
        "[trace=7e456662] | OperationalError at db_client.py:connect:42",
        "[2026-05-12 03:57:44] TRACE:shared_id | "
        "PostgreSQL pool checkout failed: connection reset by peer [req=1999] "
        "| DB_CONNECTION at psycopg_pool.py:checkout:204",
        "[2026-05-12 03:57:44.961070] TRACE:a9313726 | asyncio deadlock all "
        "tasks awaiting future never completed cycle",
        "[2026-05-12 03:57:44] TRACE:shared_id | "
        "Database connection timeout on shard 1234567890",
    ]
    for s in samples:
        print(f"IN : {s}")
        print(f"OUT: {clean_log_hybrid(s)}\n")
