"""
Расширение JiraClient для работы с ML-кластерами.

Поиск/создание задач по ML Cluster Key, управление описанием (ADF),
метками cluster_*, индексация активных задач, родительская задача дообучения.
Поле ML Cluster Key берётся из JIRA_ML_CLUSTER_FIELD в .env.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from integrations.jira_client import JiraClient, _adf_paragraph

log = logging.getLogger(__name__)


def search_issues_jql(
    client: JiraClient,
    *,
    jql: str,
    fields: Optional[list[str]] = None,
    max_results: int = 20,
) -> list[dict[str, Any]]:
    """JQL-поиск задач: сначала legacy ``POST /search``, затем ``POST /search/jql``."""
    body: dict[str, Any] = {
        "jql": jql,
        "fields": fields or ["summary", "status", "key"],
        "maxResults": max_results,
    }

    def _pick_issues(data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, dict):
            return []
        raw = data.get("issues")
        if isinstance(raw, list) and raw:
            return list(raw)
        vals = data.get("values")
        if isinstance(vals, list) and vals:
            return list(vals)
        return []

    try:
        data = client.post("/rest/api/3/search", body)
        issues = _pick_issues(data)
        if issues:
            return issues
        log.debug("Jira legacy /search: 0 issues, пробуем /search/jql для: %s", jql[:400])
    except RuntimeError as exc:
        log.debug("Jira legacy /search не удался (%s), пробуем /search/jql", exc)

    try:
        data = client.post("/rest/api/3/search/jql", body)
        return _pick_issues(data)
    except RuntimeError as exc:
        if "404" not in str(exc):
            raise
        log.debug("search/jql вернул 404: %s", exc)
        return []


def ensure_retraining_parent_issue(
    client: JiraClient,
    *,
    project_key: str,
    summary_text: str,
    active_status_names: list[str],
    issue_type_name: str = "Task",
    labels: Optional[list[str]] = None,
) -> Optional[str]:
    """
    Найти задачу с данным summary в одном из статусов ``active_status_names``;
    если нет — создать новую с тем же summary.
    """
    if not project_key or not summary_text.strip():
        return None
    statuses = [s.strip() for s in active_status_names if s.strip()]
    if not statuses:
        return None

    status_jql = ", ".join(_quote_jql(s) for s in statuses)
    jql = (
        f"project = {_quote_jql(project_key)} AND summary = {_quote_jql(summary_text.strip())} "
        f"AND status in ({status_jql}) ORDER BY updated DESC"
    )
    found = search_issues_jql(client, jql=jql, fields=["summary", "status", "key"], max_results=5)
    if found:
        key = found[0].get("key")
        if key:
            log.info("Задача дообучения: найдена существующая %s", key)
            return str(key)

    desc = (
        "Автоматически создано апробационным циклом (Sentry→SBERT→Jira).\n\n"
        "Сюда добавляются комментарии при появлении **новых отдельных ML-кластеров** "
        "(события, для которых не нашлось близкого эталонного центроида и была "
        "создана отдельная Jira-задача кластера)."
    )
    key = client.create_issue(
        project_key=project_key,
        summary=summary_text.strip()[:254],
        description_text=desc,
        issue_type_name=issue_type_name,
        priority_name=None,
        labels=labels,
    )
    log.info("Задача дообучения: создана новая %s", key)
    return key


def ensure_single_retraining_parent_issue(
    client: JiraClient,
    *,
    project_key: str,
    summary_text: str,
    issue_type_name: str = "Task",
    labels: Optional[list[str]] = None,
) -> Optional[str]:
    if not project_key or not summary_text.strip():
        return None

    jql = (
        f"project = {_quote_jql(project_key)} AND summary = {_quote_jql(summary_text.strip())} "
        f"ORDER BY created ASC"
    )
    found = search_issues_jql(client, jql=jql, fields=["summary", "status", "key"], max_results=5)
    if found:
        key = found[0].get("key")
        if key:
            log.info("Задача дообучения: используем единственную %s", key)
            return str(key)

    desc = (
        "Автоматически создано апробационным циклом (Sentry→SBERT→Jira).\n\n"
        "Сюда добавляются комментарии при появлении **новых отдельных ML-кластеров** "
        "(события, для которых не нашлось близкого эталонного центроида и была "
        "создана отдельная Jira-задача кластера)."
    )
    key = client.create_issue(
        project_key=project_key,
        summary=summary_text.strip()[:254],
        description_text=desc,
        issue_type_name=issue_type_name,
        priority_name=None,
        labels=labels,
    )
    log.info("Задача дообучения: создана новая %s", key)
    return key


_RE_CUSTOMFIELD = re.compile(r"^customfield_(\d+)$")


def _is_screen_field_error(msg: str) -> bool:
    """Jira Cloud: поле есть в схеме, но не на экране Create для типа задачи."""
    m = msg.lower()
    return (
        "cannot be set" in m
        and ("not on the appropriate screen" in m or "unknown" in m)
    ) or ("field" in m and "cannot be set" in m)


def _cluster_tag_label(ml_key: str) -> str:
    """Метка кластера для Jira UI и JQL ``labels = cluster_<class_key>`` (только [A-Za-z0-9_])."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", (ml_key or "").strip())[:200]
    return f"cluster_{s}" if s else "cluster_unknown"


def ensure_ml_cluster_trace_labels(client: JiraClient, issue_key: str, ml_key: str) -> None:
    """
    Гарантировать на задаче метку ``cluster_<class_key>``.

    Вызывается при дописывании логов в уже существующую issue (в т.ч. созданную вручную),
    чтобы дальше индекс и JQL по метке находили кластер без кастомного поля.
    """
    key = (issue_key or "").strip()
    mk = (ml_key or "").strip()
    if not key or not mk:
        return
    client.merge_issue_labels(key, [_cluster_tag_label(mk)])


def _ml_cluster_key_from_labels(fields: dict[str, Any]) -> str:
    """Достать class_key из метки ``cluster_*``; устаревшие ``mlkey_*`` ещё поддерживаются."""
    raw = fields.get("labels")
    if not isinstance(raw, list):
        return ""
    for lab in raw:
        s = str(lab or "").strip()
        if s.startswith("cluster_") and len(s) > len("cluster_"):
            return s[len("cluster_") :].strip()
    for lab in raw:
        s = str(lab or "").strip()
        if s.startswith("mlkey_") and len(s) > len("mlkey_"):
            return s[len("mlkey_") :].strip()
    return ""


def _customfield_id_to_jql(field_id: str) -> str:
    """`customfield_10050` → `cf[10050]` для JQL. Если не customfield_, оставляем как есть."""
    m = _RE_CUSTOMFIELD.match(field_id.strip())
    if m:
        return f"cf[{m.group(1)}]"
    return field_id.strip()


def _quote_jql(value: str) -> str:
    """Экранирование строки для JQL: оборачиваем в кавычки и эскейпим внутренние."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def search_issue_by_ml_key(
    client: JiraClient,
    *,
    project_key: str,
    field_id: str,
    ml_key: str,
) -> Optional[str]:
    """
    Найти ключ задачи (`ABC-123`) по значению кастомного поля. Возвращает None,
    если совпадений нет. Если несколько — берёт первое и пишет warning.

    Поиск через :func:`search_issues_jql` (сначала legacy ``POST /search``).
    """
    if not ml_key or not field_id or not project_key:
        return None

    cf_jql = _customfield_id_to_jql(field_id)
    jql = f'project = {_quote_jql(project_key)} AND {cf_jql} = {_quote_jql(ml_key)}'
    issues = search_issues_jql(
        client,
        jql=jql,
        fields=["summary", field_id],
        max_results=5,
    )

    if not issues:
        return None
    if len(issues) > 1:
        log.warning("По ML Cluster Key=%s найдено %d задач — берём первую", ml_key, len(issues))
    key = issues[0].get("key")
    return str(key) if key else None


def _try_set_ml_cluster_field_on_issue(
    client: JiraClient,
    issue_key: str,
    field_id: str,
    ml_key: str,
) -> bool:
    """
    Записать значение в кастомное поле уже созданной задачи (PUT /issue).
    """
    if not issue_key or not field_id or not (ml_key or "").strip():
        return False
    try:
        client.put(
            f"/rest/api/3/issue/{issue_key}",
            {"fields": {field_id: (ml_key or "").strip()}},
        )
        log.info("Jira: на задачу %s записано поле %s=%r (PUT после create)", issue_key, field_id, ml_key)
        return True
    except RuntimeError as exc:
        log.warning(
            "Jira: PUT %s на %s не удался (экран Edit / тип поля / контекст проекта): %s",
            field_id,
            issue_key,
            exc,
        )
        return False


def create_issue_with_ml_key(
    client: JiraClient,
    *,
    project_key: str,
    summary: str,
    description_text: str,
    ml_key: str,
    field_id: str,
    issue_type_name: str = "Task",
    priority_name: Optional[str] = None,
    labels: Optional[list[str]] = None,
) -> str:
    """
    Создать задачу с заполненным кастомным полем `ML Cluster Key`.
    Всегда добавляется служебная метка ``cluster_<class_key>`` 
    Возвращает ключ созданной задачи.
    """
    merged_labels = list(labels or [])
    cluster_label = _cluster_tag_label(ml_key)
    if cluster_label not in merged_labels:
        merged_labels.append(cluster_label)

    fields: dict[str, Any] = {
        "project": {"key": project_key},
        "summary": summary[:254],
        "description": _adf_paragraph(description_text[:32700]),
        "issuetype": {"name": issue_type_name},
        field_id: ml_key,
    }
    if priority_name:
        fields["priority"] = {"name": priority_name}
    if merged_labels:
        clean_labels = [re.sub(r"\s+", "_", str(x).strip())[:255] for x in merged_labels if str(x).strip()][:50]
        if clean_labels:
            fields["labels"] = clean_labels

    try:
        out = client.post("/rest/api/3/issue", {"fields": fields})
    except RuntimeError as exc:
        if not _is_screen_field_error(str(exc)):
            raise
        log.warning(
            "Jira: поле %s недоступно при создании задачи — создаём без него, "
            "ключ %s в описании и метке %s. Добавьте поле на Create screen в Jira.",
            field_id,
            ml_key,
            cluster_label,
        )
        desc_fallback = (
            f"*ML Cluster Key:* `{ml_key}`\n\n"
            f"_Поле {field_id} не на экране создания — ключ продублирован здесь и в метке `{cluster_label}`._\n\n"
            f"{description_text}"
        )[:32700]
        key = client.create_issue(
            project_key=project_key,
            summary=summary,
            description_text=desc_fallback,
            issue_type_name=issue_type_name,
            priority_name=priority_name,
            labels=merged_labels,
        )
        _try_set_ml_cluster_field_on_issue(client, key, field_id, ml_key)
        return key

    key = out.get("key")
    if not key:
        raise RuntimeError(f"Jira не вернул key для нового issue: {json.dumps(out)[:400]}")
    return str(key)


def add_comment(client: JiraClient, issue_key: str, text: str) -> None:
    """Добавить простой текстовый комментарий (ADF-параграф) к задаче."""
    if not issue_key:
        raise ValueError("issue_key пустой")
    body = {"body": _adf_paragraph(text[:32700])}
    client.post(f"/rest/api/3/issue/{issue_key}/comment", body)


def _adf_extract_plain(doc: Any) -> str:
    """Грубое извлечение текста из ADF (достаточно для описаний из `_adf_paragraph`)."""
    if not doc or not isinstance(doc, dict):
        return ""
    if doc.get("type") != "doc":
        return ""
    chunks: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "text":
            chunks.append(str(node.get("text") or ""))
            return
        for child in node.get("content") or []:
            walk(child)

    for block in doc.get("content") or []:
        walk(block)
        chunks.append("\n")
    return "".join(chunks).rstrip()


def append_plain_to_issue_description(
    client: JiraClient,
    issue_key: str,
    append_text: str,
    *,
    max_total_len: int = 32700,
) -> None:
    if not append_text.strip():
        return
    data = client.get_issue_json(issue_key, fields="description")
    desc = (data.get("fields") or {}).get("description")
    head = _adf_extract_plain(desc) if desc else ""
    combined = (head + "\n\n" + append_text.strip()).strip()
    if len(combined) > max_total_len:
        marker = "\n\n… [описание усечено по лимиту Jira]\n"
        combined = combined[: max_total_len - len(marker)] + marker
    client.update_issue_description_adf(issue_key, _adf_paragraph(combined[:max_total_len]))


_ML_CLUSTER_SUMMARY_RE = re.compile(r"^\[ML-cluster\s+([^\]]+)\]", re.IGNORECASE)
_TECH_CLUSTER_KEY_RE = re.compile(
    r"Технический\s+ключ\s+кластера:\s*\*?\s*(\S+)",
    re.IGNORECASE,
)


def _customfield_value_to_plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        if isinstance(value.get("value"), str):
            return str(value["value"]).strip()
        if isinstance(value.get("name"), str):
            return str(value["name"]).strip()
        if value.get("type") == "doc":
            return _adf_extract_plain(value).strip()
    return str(value).strip()


def extract_ml_cluster_key_from_issue_fields(
    fields: dict[str, Any],
    *,
    field_id: str,
) -> str:
    """Извлечь ML Cluster Key из кастомного поля, префикса summary, описания или меток ``cluster_*``"""
    summary = str(fields.get("summary") or "").strip()
    fid = (field_id or "").strip()
    if fid:
        s = _customfield_value_to_plain(fields.get(fid))
        if s:
            return s
    m = _ML_CLUSTER_SUMMARY_RE.match(summary)
    if m:
        return m.group(1).strip()
    desc = fields.get("description")
    plain = _adf_extract_plain(desc) if desc else ""
    m2 = _TECH_CLUSTER_KEY_RE.search(plain)
    if m2:
        return m2.group(1).strip()
    from_label = _ml_cluster_key_from_labels(fields)
    if from_label:
        return from_label
    return ""


def _issues_chunk_from_search_payload(data: Any) -> list[dict[str, Any]]:
    """Один ответ ``/search`` или ``/search/jql``: ``issues`` либо ``values``."""
    if not isinstance(data, dict):
        return []
    raw = data.get("issues")
    if isinstance(raw, list) and raw:
        return list(raw)
    vals = data.get("values")
    if isinstance(vals, list) and vals:
        return list(vals)
    return []


def search_issues_jql_paginated(
    client: JiraClient,
    *,
    jql: str,
    fields: list[str],
    page_size: int = 50,
    max_issues: int = 2000,
) -> list[dict[str, Any]]:
    """
    Постраничный JQL-поиск.
    """
    out: list[dict[str, Any]] = []
    next_token: Optional[str] = None
    while len(out) < max_issues:
        mr = min(page_size, max_issues - len(out))
        body_j: dict[str, Any] = {"jql": jql, "maxResults": mr, "fields": fields}
        if next_token:
            body_j["nextPageToken"] = next_token
        try:
            data = client.post("/rest/api/3/search/jql", body_j)
        except RuntimeError as exc:
            if "404" not in str(exc):
                log.warning("Jira: paginated /search/jql сбой: %s", exc)
                break
            log.debug("Jira: /search/jql 404 — fallback на legacy /search")
            return _search_issues_jql_paginated_legacy_only(
                client, jql=jql, fields=fields, page_size=page_size, max_issues=max_issues
            )
        chunk = _issues_chunk_from_search_payload(data)
        if not chunk:
            break
        out.extend(chunk)
        if not isinstance(data, dict):
            break
        raw_nt = data.get("nextPageToken")
        if raw_nt is None or (isinstance(raw_nt, str) and not raw_nt.strip()):
            break
        next_token = str(raw_nt)
    if out:
        return out
    return _search_issues_jql_paginated_legacy_only(
        client, jql=jql, fields=fields, page_size=page_size, max_issues=max_issues
    )


def _search_issues_jql_paginated_legacy_only(
    client: JiraClient,
    *,
    jql: str,
    fields: list[str],
    page_size: int,
    max_issues: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    start_at = 0
    while len(out) < max_issues:
        mr = min(page_size, max_issues - len(out))
        body: dict[str, Any] = {
            "jql": jql,
            "startAt": start_at,
            "maxResults": mr,
            "fields": fields,
        }
        try:
            data = client.post("/rest/api/3/search", body)
        except RuntimeError as exc:
            log.warning("Jira: paginated legacy /search сбой startAt=%s: %s", start_at, exc)
            break
        chunk = _issues_chunk_from_search_payload(data)
        if not chunk:
            break
        out.extend(chunk)
        if len(chunk) < mr:
            break
        start_at += len(chunk)
    return out


def _norm_status_jira(name: str) -> str:
    return (name or "").strip().casefold()


def _pick_issue_for_ml_cluster(
    issues: list[dict[str, Any]],
    *,
    ml_key: str,
    field_id: str,
    allowed_status_norm: set[str],
    require_allowed_status: bool,
) -> Optional[str]:
    """
    Выбрать ключ задачи из списка поиска: статус (если нужен) в ``allowed_status_norm``,
    из полей извлекается тот же ML-кластер, что и ``ml_key``.
    """
    want = (ml_key or "").strip()
    if not want:
        return None
    fid = (field_id or "").strip()
    for issue in issues:
        fields_d = issue.get("fields")
        if not isinstance(fields_d, dict):
            continue
        st = str((fields_d.get("status") or {}).get("name") or "").strip()
        if require_allowed_status and _norm_status_jira(st) not in allowed_status_norm:
            continue
        ck = extract_ml_cluster_key_from_issue_fields(fields_d, field_id=fid).strip()
        if ck == want:
            k = issue.get("key")
            if k:
                return str(k)
    return None


def build_active_cluster_issue_index(
    client: JiraClient,
    *,
    project_key: str,
    field_id: str,
    allowed_status_names: list[str],
    retraining_summary: str = "",
    max_issues: int = 2000,
) -> dict[str, str]:
    """
    Для задач проекта в ``statusCategory != Done`` с именем статуса из
    ``allowed_status_names`` строит словарь ``cluster_key -> issue_key``.

    При нескольких задачах на один ключ оставляет ту, у которой ``updated`` новее.
    """
    allowed = {_norm_status_jira(s) for s in allowed_status_names if s.strip()}
    if not allowed or not (project_key or "").strip():
        return {}
    pq = _quote_jql(project_key.strip())
    jql = f"project = {pq} AND statusCategory != Done ORDER BY updated DESC"
    fid = (field_id or "").strip()
    flds = ["summary", "status", "key", "updated", "description", "labels"]
    if fid:
        flds.append(fid)
    issues = search_issues_jql_paginated(
        client,
        jql=jql,
        fields=flds,
        max_issues=max_issues,
    )
    rs = (retraining_summary or "").strip()
    best: dict[str, tuple[str, str]] = {}

    for issue in issues:
        fields_d = issue.get("fields")
        if not isinstance(fields_d, dict):
            continue
        st = str((fields_d.get("status") or {}).get("name") or "").strip()
        if _norm_status_jira(st) not in allowed:
            continue
        summ = str(fields_d.get("summary") or "").strip()
        if rs and summ == rs:
            continue
        ck = extract_ml_cluster_key_from_issue_fields(fields_d, field_id=fid)
        if not ck:
            continue
        ikey = str(issue.get("key") or "").strip()
        if not ikey:
            continue
        updated = str(fields_d.get("updated") or "")
        prev = best.get(ck)
        if prev is None or updated > prev[1]:
            best[ck] = (ikey, updated)
    return {k: v[0] for k, v in best.items()}


def search_issue_by_ml_key_in_statuses(
    client: JiraClient,
    *,
    project_key: str,
    field_id: str,
    ml_key: str,
    status_names: list[str],
    max_results: int = 5,
) -> Optional[str]:
    """
    Ключ задачи с данным ML Cluster Key, если статус входит в ``status_names``.
    Иначе None. При нескольких совпадениях — самая недавно обновлённая.
    """
    if not ml_key or not project_key:
        return None
    statuses = [s.strip() for s in status_names if s.strip()]
    if not statuses:
        return None
    status_jql = ", ".join(_quote_jql(s) for s in statuses)
    pq = _quote_jql(project_key)
    heads: list[tuple[str, str]] = [
        ("status_explicit", f"project = {pq} AND status in ({status_jql}) "),
        ("status_category_open", f"project = {pq} AND statusCategory != Done "),
    ]

    strategies: list[tuple[str, str]] = []
    field_id = (field_id or "").strip()
    if field_id:
        cf_jql = _customfield_id_to_jql(field_id)
        strategies.append(("custom_field", f"AND {cf_jql} = {_quote_jql(ml_key)} "))
    strategies.extend(
        [
            ("summary_ml_token", f"AND summary ~ {_quote_jql(f'ML-cluster {ml_key}')} "),
            ("summary_ml_bracket", f"AND summary ~ {_quote_jql(f'[ML-cluster {ml_key}]')} "),
            (
                "description_tech_key",
                f"AND description ~ {_quote_jql(f'Технический ключ кластера: {ml_key}')} ",
            ),
            ("label_cluster", f"AND labels = {_quote_jql(_cluster_tag_label(ml_key))} "),
        ]
    )

    fields = ["summary", "status", "key", "description", "labels"] + ([field_id] if field_id else [])
    for head_name, head in heads:
        for strategy, cond in strategies:
            jql = f"{head}{cond}ORDER BY updated DESC"
            try:
                found = search_issues_jql(
                    client,
                    jql=jql,
                    fields=fields,
                    max_results=max_results,
                )
            except RuntimeError as exc:
                log.warning(
                    "Jira: JQL-стратегия %s/%s для ML key=%r не выполнилась (%s)",
                    head_name,
                    strategy,
                    ml_key,
                    exc,
                )
                continue
            if not found:
                log.debug(
                    "Jira: %s/%s — 0 issues ml_key=%r. JQL: %s",
                    head_name,
                    strategy,
                    ml_key,
                    jql[:600],
                )
                continue
            allow_norm = {_norm_status_jira(s) for s in statuses}
            key = _pick_issue_for_ml_cluster(
                found,
                ml_key=ml_key,
                field_id=field_id,
                allowed_status_norm=allow_norm,
                require_allowed_status=True,
            )
            if not key:
                log.debug(
                    "Jira: %s/%s — после фильтра статуса/ключа не осталось issue ml_key=%r",
                    head_name,
                    strategy,
                    ml_key,
                )
                continue
            if strategy != "custom_field" or head_name != "status_explicit":
                log.info(
                    "Jira: найдена задача %s для ML key=%r (%s + %s)",
                    key,
                    ml_key,
                    head_name,
                    strategy,
                )
            return str(key)
    return None
