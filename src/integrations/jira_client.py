"""Минимальный клиент Jira Cloud (REST) на email + API token."""

from __future__ import annotations

import json
import re
from typing import Any

import requests


def _sanitize_jira_label(name: str) -> str:
    """Jira Cloud: в имени метки не должно быть пробелов — заменяем на подчёркивание."""
    s = re.sub(r"\s+", "_", (name or "").strip())
    return s[:255] if s else s


def _adf_paragraph(text: str) -> dict[str, Any]:
    """Описание задачи в формате Atlassian Document Format (API v3)."""
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": text}],
            }
        ],
    }


class JiraClient:
    def __init__(self, *, base_url: str, email: str, api_token: str) -> None:
        self.base = base_url.rstrip("/")
        self._auth = (email, api_token)
        self._session = requests.Session()
        self._session.auth = self._auth
        self._session.headers["Accept"] = "application/json"
        self._session.headers["Content-Type"] = "application/json"

    def get(self, path: str, **kwargs: Any) -> Any:
        r = self._session.get(f"{self.base}{path}", timeout=60, **kwargs)
        if r.status_code >= 400:
            raise RuntimeError(f"Jira GET {path} → {r.status_code}: {r.text[:800]}")
        return r.json() if r.text else {}

    def post(self, path: str, json_body: dict[str, Any]) -> Any:
        r = self._session.post(f"{self.base}{path}", data=json.dumps(json_body), timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"Jira POST {path} → {r.status_code}: {r.text[:800]}")
        return r.json() if r.text else {}

    def put(self, path: str, json_body: dict[str, Any]) -> None:
        r = self._session.put(f"{self.base}{path}", data=json.dumps(json_body), timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"Jira PUT {path} → {r.status_code}: {r.text[:800]}")

    def update_issue_priority(self, issue_key: str, priority_name: str) -> None:
        self.put(f"/rest/api/3/issue/{issue_key}", {"fields": {"priority": {"name": priority_name}}})

    def update_issue_labels(self, issue_key: str, labels: list[str]) -> None:
        """Полная замена списка меток задачи."""
        clean = [_sanitize_jira_label(str(x)) for x in labels if str(x).strip()][:50]
        self.put(f"/rest/api/3/issue/{issue_key}", {"fields": {"labels": clean}})

    def merge_issue_labels(self, issue_key: str, labels_to_add: list[str]) -> None:
        """Добавить метки к уже существующим на задаче (без дублей по точному совпадению)."""
        if not issue_key or not labels_to_add:
            return
        data = self.get_issue_json(issue_key, fields="labels")
        cur: list[str] = [
            str(x) for x in ((data.get("fields") or {}).get("labels") or []) if str(x).strip()
        ]
        for raw in labels_to_add:
            sx = _sanitize_jira_label(str(raw))
            if sx and sx not in cur:
                cur.append(sx)
        self.update_issue_labels(issue_key, cur[:50])

    def create_issue(
        self,
        *,
        project_key: str,
        summary: str,
        description_text: str,
        issue_type_name: str,
        priority_name: str | None,
        labels: list[str] | None = None,
    ) -> str:
        fields: dict[str, Any] = {
            "project": {"key": project_key},
            "summary": summary[:254],
            "description": _adf_paragraph(description_text[:32700]),
            "issuetype": {"name": issue_type_name},
        }
        if priority_name:
            fields["priority"] = {"name": priority_name}
        if labels:
            fields["labels"] = [
                _sanitize_jira_label(str(x)) for x in labels if str(x).strip()
            ][:50]
        out = self.post("/rest/api/3/issue", {"fields": fields})
        key = out.get("key")
        if not key:
            raise RuntimeError(f"Jira не вернул key: {out}")
        return str(key)

    def get_issue_status_name(self, issue_key: str) -> str:
        data = self.get(f"/rest/api/3/issue/{issue_key}?fields=status")
        st = (data.get("fields") or {}).get("status") or {}
        return str(st.get("name") or "")

    def get_transitions(self, issue_key: str) -> list[dict[str, Any]]:
        data = self.get(f"/rest/api/3/issue/{issue_key}/transitions")
        return list(data.get("transitions") or [])

    def transition_issue(self, issue_key: str, transition_id: str) -> None:
        self.post(
            f"/rest/api/3/issue/{issue_key}/transitions",
            {"transition": {"id": transition_id}},
        )

    def get_issue_json(self, issue_key: str, *, fields: str) -> dict[str, Any]:
        return self.get(f"/rest/api/3/issue/{issue_key}?fields={fields}")

    def update_issue_description_adf(self, issue_key: str, description_adf: dict[str, Any]) -> None:
        self.put(
            f"/rest/api/3/issue/{issue_key}",
            {"fields": {"description": description_adf}},
        )
