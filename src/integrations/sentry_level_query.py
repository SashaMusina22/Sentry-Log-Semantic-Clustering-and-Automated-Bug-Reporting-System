from __future__ import annotations

SENTRY_DEFAULT_LEVEL_FILTER = "level:[warning error fatal]"
_ALLOWED_SENTRY_LEVEL_TOKENS = frozenset({"fatal", "critical", "error", "warning", "info", "debug"})


def sentry_level_filter_suffix(levels_csv: str) -> str:
    raw = (levels_csv or "").strip()
    if not raw:
        return SENTRY_DEFAULT_LEVEL_FILTER
    parts: list[str] = []
    seen: set[str] = set()
    for p in raw.split(","):
        k = p.strip().lower()
        if k in _ALLOWED_SENTRY_LEVEL_TOKENS and k not in seen:
            seen.add(k)
            parts.append(k)
    if not parts:
        return SENTRY_DEFAULT_LEVEL_FILTER
    return f"level:[{' '.join(parts)}]"
