"""Управление версиями дообученных моделей SBERT."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

MODELS_DIR = Path("models")
VERSIONS_FILE = MODELS_DIR / "versions.json"


def get_next_version() -> int:
    """Следующий номер версии по каталогам models/sbert_finetuned_vN."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    versions = _load_versions()
    max_v = 0
    for entry in versions:
        match = re.search(r"sbert_finetuned_v(\d+)", entry.get("path", ""))
        if match:
            max_v = max(max_v, int(match.group(1)))
    for path in MODELS_DIR.glob("sbert_finetuned_v*"):
        match = re.search(r"sbert_finetuned_v(\d+)$", path.name)
        if match:
            max_v = max(max_v, int(match.group(1)))
    return max_v + 1


def save_version_info(version: int, stats: dict | None = None) -> None:
    """Добавить запись о новой версии в models/versions.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    versions = _load_versions()
    versions.append(
        {
            "version": version,
            "path": f"models/sbert_finetuned_v{version}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "stats": stats or {},
        }
    )
    VERSIONS_FILE.write_text(json.dumps(versions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def get_model_path(version: int | str | None = None) -> str | None:
    """Путь к модели по номеру версии; None или 'latest' — последняя запись."""
    versions = _load_versions()
    if not versions:
        return None
    if version is None or version == "latest":
        return versions[-1]["path"]
    for entry in versions:
        if entry["version"] == version:
            return entry["path"]
    return None


def list_versions() -> list[dict]:
    """Вывести список версий и вернуть его."""
    versions = _load_versions()
    if not versions:
        print("Нет сохранённых версий")
        return []
    print("\nДоступные версии моделей:")
    print("=" * 60)
    for entry in versions:
        path = entry.get("path", "")
        exists = "ok" if Path(path).exists() else "missing"
        print(f"  [{exists}] v{entry['version']}: {path}")
        created = entry.get("created_at", "")[:19]
        if created:
            print(f"      создана: {created}")
    return versions


def _load_versions() -> list[dict]:
    if not VERSIONS_FILE.exists():
        return []
    with VERSIONS_FILE.open(encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


if __name__ == "__main__":
    list_versions()
