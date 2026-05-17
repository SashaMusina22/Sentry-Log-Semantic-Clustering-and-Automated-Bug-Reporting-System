"""Именование кластеров и LLM-приоритет P0–P4 (Ollama) для ml_cluster_loop."""

from __future__ import annotations

from typing import Any

import pandas as pd

from prioritization.ollama_client import ollama_chat_json

_VALID_PRIORITY_BANDS = frozenset({"P0", "P1", "P2", "P3", "P4"})


def _format_log_samples_block(lines: list[str]) -> str:
    body = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(lines))
    return f"Примеры логов из одного кластера (первые {len(lines)} сообщений):\n\n{body}"


def _format_priority_cluster_user_message(
    lines: list[str],
    *,
    title_ru: str,
    description_ru: str,
    count: int,
    rule_score: float,
) -> str:
    log_body = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(lines))
    logs_block = f"Примеры логов из кластера:\n\n{log_body}"
    ctx = (
        "Дополнительный контекст (уже сформулированное название кластера):\n"
        f"Название: {title_ru}\n"
        f"Описание: {description_ru}\n"
        f"Частота в выборке: n={count}, rule_score={rule_score:.3f}"
    )
    return f"{logs_block}\n\n{ctx}"


def _coerce_ollama_priority_dict(out: Any) -> dict[str, Any] | None:
    """Один объект {priority_band, rationale_ru}; модель иногда оборачивает в список или ключ."""
    if isinstance(out, list) and out:
        out = out[0]
    if not isinstance(out, dict):
        return None
    if "priority_band" in out:
        return out
    for k in ("result", "answer", "data", "priority", "response"):
        v = out.get(k)
        if isinstance(v, dict) and "priority_band" in v:
            return v
    return None


def name_clusters_ollama(
    *,
    samples: dict[int, list[str]],
    ollama_base: str,
    ollama_model: str,
) -> list[dict[str, Any]]:
    system = """Ты — инженер по надёжности (SRE). Тебе будут показаны несколько примеров логов ошибок, которые относятся к одному семантическому кластеру (то есть примерно к одной проблеме).

Твоя задача — по этим примерам придумать:
- Короткий ключ (cluster_key) на латинице в стиле snake_case (например, "database_connection_refused", "disk_space_exhausted").
- Понятное, краткое название кластера на русском (title_ru, не более 80 символов).
- Краткое описание проблемы на русском (description_ru, 1–2 предложения), объясняющее суть ошибки.

Формат ответа — строго JSON, без лишнего текста до или после:
{
  "cluster_key": "строка_латиница",
  "title_ru": "Название на русском",
  "description_ru": "Описание на русском"
}

Ниже приведены примеры для разных типов кластеров.

Пример 1 (DB_CONNECTION)

Логи:
1. ConnectionError: Failed to connect to PostgreSQL at 192.168.1.42
2. Database connection timeout on shard 123
3. OperationalError: could not connect to server: Connection refused
4. Can't reach the database server, please check your network
5. Database unreachable: connection pool exhausted

Ответ:
{
  "cluster_key": "database_connection_refused_timeout",
  "title_ru": "Сбои подключения к базе данных",
  "description_ru": "Ошибки соединения с СУБД (PostgreSQL, MySQL и др.): таймауты, отказы связи, исчерпание пула соединений. Приводит к недоступности данных."
}

Пример 2 (AUTH_TOKEN)

Логи:
1. ValueError: Invalid token for session_id: abc123
2. Expired JWT signature in session xyz
3. 401 Unauthorized: token validation failed
4. Your session has expired, please log in again
5. Token verification failed: invalid signature

Ответ:
{
  "cluster_key": "auth_token_invalid_expired",
  "title_ru": "Ошибки аутентификации: недействительный или просроченный токен",
  "description_ru": "Проблемы с валидацией JWT, API-ключей или сессий. Пользователи не могут авторизоваться, требуется повторный вход."
}

Пример 3 (DISK_SPACE)

Логи:
1. OSError: [Errno 28] No space left on device: '/var/log/app.log'
2. Disk full error at /dev/sda1
3. Could not write to temp, reason: ENOSPC (No space left)
4. The disk is completely full, can't save any more data
5. Storage layer reported: no remaining capacity

Ответ:
{
  "cluster_key": "disk_space_exhausted",
  "title_ru": "Заканчивается свободное место на диске",
  "description_ru": "Файловая система заполнена, запись данных невозможна. Может привести к остановке сервисов и потере логов."
}

Пример 4 (MEMORY_LEAK)

Логи:
1. MemoryError: Out of memory while processing process_12345
2. Fatal: heap out of memory in worker_789
3. System killed the process because it consumed too much memory
4. Memory threshold exceeded, triggering OOM killer
5. Container killed due to memory limit (OOMKilled)

Ответ:
{
  "cluster_key": "out_of_memory_oom_killer",
  "title_ru": "Нехватка памяти и срабатывание OOM Killer",
  "description_ru": "Процессы потребляют слишком много памяти, операционная система принудительно завершает их. Возможны падения сервисов и утечки памяти."
}

Пример 5 (FILE_NOT_FOUND)

Логи:
1. FileNotFoundError: [Errno 2] No such file: 'config/app.yaml'
2. Missing required asset: static/images/icon.png
3. Could not open /etc/app/settings.json: File not found
4. Required file 'database.conf' does not exist in classpath
5. IOError: file not found at path /var/lib/data

Ответ:
{
  "cluster_key": "missing_required_file",
  "title_ru": "Отсутствие необходимых файлов или конфигураций",
  "description_ru": "Система не может найти ожидаемый файл (конфигурацию, ассет, ресурс). Приводит к ошибкам при загрузке или работе модулей."
}

Пример 6 (NETWORK_API)

Логи:
1. TimeoutError: Request to API /v1/payments timed out after 30s
2. 504 Gateway Timeout on upstream server api-backend
3. ServiceUnavailable: Upstream connection reset by peer
4. HTTP request failed: connection refused to api.example.com
5. gRPC deadline exceeded calling PaymentService.Process

Ответ:
{
  "cluster_key": "upstream_api_timeout_unreachable",
  "title_ru": "Сетевые ошибки при вызове внешних API",
  "description_ru": "Таймауты, сброс соединения или недоступность вышестоящих сервисов. Влияет на интеграцию с внешними системами."
}

Пример 7 (DATABASE_CLUSTER_DOWN)

Логи:
1. DATABASE CLUSTER IS DOWN: All replicas unreachable
2. CRITICAL: Entire database cluster failed - complete outage
3. Database cluster unavailable: all nodes reporting failure
4. EMERGENCY: Database cluster has crashed, service unavailable
5. All database nodes are down - cluster is offline

Ответ:
{
  "cluster_key": "database_cluster_complete_outage",
  "title_ru": "Полный отказ кластера базы данных",
  "description_ru": "Все узлы БД недоступны, сервис полностью теряет возможность читать/писать данные. Катастрофическая авария."
}

Пример 8 (SLOW_QUERY_DEGRADED)

Логи:
1. WARNING: Query took 5 seconds to complete (slow)
2. Performance degradation: database query slower than usual
3. Query execution time exceeded threshold: 3.2s (normal: 0.1s)
4. Slow query detected: SELECT * FROM logs (took 8 seconds)
5. Database response time increased to 200ms (normal: 50ms)

Ответ:
{
  "cluster_key": "slow_database_queries",
  "title_ru": "Медленные запросы к базе данных",
  "description_ru": "Запросы выполняются дольше обычного, что ухудшает производительность, но сервис остаётся доступным."
}

Пример 9 (HTTP_NOT_FOUND)

Логи:
1. HTTP Error 404: Not Found resource /api/v1/user/999
2. 404 Not Found for GET /static/js/main.js
3. Client error 404 Unknown route /admin/delete
4. REST handler missing mapping for DELETE /v2/items/xxx
5. CloudFront ERROR: The request could not be satisfied, 404

Ответ:
{
  "cluster_key": "http_404_not_found",
  "title_ru": "Ошибки 404 — ресурс не найден",
  "description_ru": "Клиенты запрашивают несуществующие URL или статические файлы. Не критично, но может указывать на сломанные ссылки или старые клиенты."
}

Пример 10 (PERMISSION_DENIED)

Логи:
1. PermissionError: [Errno 13] Permission denied opening '/etc/secrets/key'
2. AccessDeniedException Principal user lacks s3:GetObject
3. Kube RBAC forbids verb 'create' on pods in namespace default
4. SELinux avc denied: read on /var/lib/data
5. chmod: changing permissions Operation not permitted

Ответ:
{
  "cluster_key": "permission_denied_access_error",
  "title_ru": "Ошибки доступа — недостаточно прав",
  "description_ru": "Процессу или пользователю не хватает прав на файл, API, ресурс Kubernetes или S3. Требуется настройка разрешений."
}

Пример 11 (THREADING_DEADLOCK)

Логи:
1. Deadlock detected waiting for mutex lock_0x7f3a, holders thread-1/thread-2
2. lock ordering violation cyclic dependency involving connection pool
3. java.lang.IllegalMonitorStateException potential deadlock
4. asyncio deadlock: all tasks awaiting future never completed
5. postgresql deadlock_detected: Process 123 waits ShareLock

Ответ:
{
  "cluster_key": "threading_deadlock",
  "title_ru": "Взаимная блокировка (deadlock) потоков или транзакций",
  "description_ru": "Два или более процесса ожидают ресурсы друг друга, останавливая выполнение. Приводит к зависаниям и снижению пропускной способности."
}

Пример 12 (CIRCUIT_BREAKER_OPEN)

Логи:
1. CircuitBreakerOpen: upstream payments failures exceeded threshold
2. Hystrix short-circuited dependency 'userservice' rejecting calls
3. resilience4j CircuitBreaker 'orders' is OPEN
4. Istio outlier_detection ejected host reviews-v2
5. Polly breaker isolating downstream endpoint /v1/checkout

Ответ:
{
  "cluster_key": "circuit_breaker_open",
  "title_ru": "Сработал Circuit Breaker — отказ вышестоящего сервиса",
  "description_ru": "Из-за повторяющихся ошибок или таймаутов цепь разомкнута, вызовы блокируются для защиты системы. Сервис временно недоступен."
}

Теперь твоя очередь. Ниже приведены реальные логи ошибок из одного кластера. Сгенерируй для них cluster_key, title_ru, description_ru.
"""
    rows: list[dict[str, Any]] = []
    for cid in sorted(samples.keys()):
        ex = samples[cid]
        user = _format_log_samples_block(ex)
        obj = ollama_chat_json(
            base_url=ollama_base,
            model=ollama_model,
            system=system,
            user=user,
        )
        rows.append(
            {
                "cluster_id": cid,
                "cluster_key": str(obj.get("cluster_key", f"cluster_{cid}")).strip(),
                "title_ru": str(obj.get("title_ru", "")).strip(),
                "description_ru": str(obj.get("description_ru", "")).strip(),
            }
        )
    return rows


def llm_priorities_ollama(
    *,
    names: list[dict[str, Any]],
    scores: pd.DataFrame,
    samples: dict[int, list[str]],
    ollama_base: str,
    ollama_model: str,
) -> list[dict[str, Any]]:
    def _cid(x: Any) -> int:
        return int(float(x))

    by_id = {_cid(r["cluster_id"]): r for _, r in scores.iterrows()}
    system = """Ты — инженер по надёжности (SRE). Тебе будут показаны несколько примеров логов из одного семантического кластера. Оцени критичность (приоритет) этих ошибок по шкале P0–P4.

Используй следующие критерии:

- P0 — полная недоступность критического сервиса, потеря данных, авария всей системы. Примеры: кластер базы данных полностью упал, диск переполнен и запись невозможна, Redis кластер не отвечает.
- P1 — серьёзные сбои, влияющие на большинство пользователей, требуется срочное вмешательство. Примеры: массовые ошибки подключения к БД, отказы аутентификации, таймауты API.
- P2 — значительные проблемы, затрагивающие часть пользователей, но есть обходные пути или частичное восстановление. Примеры: 404 ошибки на некоторых маршрутах, отказы доступа к определённым файлам, дедлоки потоков.
- P3 — незначительные ошибки, не влияющие на бизнес-логику, временные сбои или проблемы производительности. Примеры: медленные запросы, временные сетевые глитчи (которые ретраятся), предупреждения о квотах API.
- P4 — информационные сообщения, не требующие немедленной реакции. Примеры: высокий miss rate в кэше, плановые предупреждения о лимитах, фоновые задачи с нефатальными ошибками.

На основе примеров логов выбери один уровень приоритета и кратко обоснуй его (одно предложение). Ответ верни в формате JSON:

{
  "priority_band": "P0|P1|P2|P3|P4",
  "rationale_ru": "Краткое обоснование выбора приоритета"
}

Ниже приведены примеры для разных типов кластеров.

Пример 1 (DATABASE_CLUSTER_DOWN)

Логи:
1. DATABASE CLUSTER IS DOWN: All replicas unreachable
2. CRITICAL: Entire database cluster failed - complete outage
3. Database cluster unavailable: all nodes reporting failure
4. EMERGENCY: Database cluster has crashed, service unavailable
5. All database nodes are down - cluster is offline

Ответ:
{
  "priority_band": "P0",
  "rationale_ru": "Полный отказ кластера базы данных, сервис полностью недоступен — критическая авария."
}

Пример 2 (DISK_SPACE)

Логи:
1. OSError: [Errno 28] No space left on device: '/var/log/app.log'
2. Disk full error at /dev/sda1
3. Could not write to temp, reason: ENOSPC (No space left)
4. Storage exhausted: cannot allocate new inodes
5. Wal segment rotation failed errno=28 device full

Ответ:
{
  "priority_band": "P0",
  "rationale_ru": "Диск полностью заполнен, запись данных невозможна, сервис может остановиться."
}

Пример 3 (MEMORY_LEAK)

Логи:
1. MemoryError: Out of memory while processing process_12345
2. Fatal: heap out of memory in worker_789
3. System killed the process because it consumed too much memory
4. Container killed due to memory limit (OOMKilled)
5. RSS grew to 4GB exceeding soft limit watchdog SIGTERM

Ответ:
{
  "priority_band": "P1",
  "rationale_ru": "Нехватка памяти вызывает падение процессов, сервис теряет часть мощности, но не полностью останавливается."
}

Пример 4 (DB_CONNECTION)

Логи:
1. ConnectionError: Failed to connect to PostgreSQL at 192.168.1.42
2. Database connection timeout on shard 123
3. OperationalError: could not connect to server: Connection refused
4. Database unreachable: connection pool exhausted
5. Too many connections for user 'app' host '10.0.0.5:5432'

Ответ:
{
  "priority_band": "P1",
  "rationale_ru": "Массовые ошибки подключения к БД делают сервис недоступным для большинства пользователей."
}

Пример 5 (AUTH_TOKEN)

Логи:
1. ValueError: Invalid token for session_id: abc123
2. Expired JWT signature in session xyz
3. 401 Unauthorized: token validation failed
4. OAuth2 token refresh failed: invalid grant
5. Signed URL signature expired

Ответ:
{
  "priority_band": "P1",
  "rationale_ru": "Ошибки аутентификации блокируют доступ пользователей, сервис теряет возможность различать клиентов."
}

Пример 6 (HTTP_NOT_FOUND)

Логи:
1. HTTP Error 404: Not Found resource /api/v1/user/999
2. 404 Not Found for GET /static/js/main.js
3. Client error 404 Unknown route /admin/delete
4. CloudFront ERROR: The request could not be satisfied, 404
5. GraphQL field resolver returned null treated as NOT_FOUND

Ответ:
{
  "priority_band": "P2",
  "rationale_ru": "Ошибки 404 влияют на часть запросов, но сервис в целом работает, могут быть сломаны ссылки."
}

Пример 7 (PERMISSION_DENIED)

Логи:
1. PermissionError: [Errno 13] Permission denied opening '/etc/secrets/key'
2. AccessDeniedException Principal user lacks s3:GetObject
3. Kube RBAC forbids verb 'create' on pods
4. SELinux avc denied: read on /var/lib/data
5. GCP IAM precondition failed viewer cannot delete dataset

Ответ:
{
  "priority_band": "P2",
  "rationale_ru": "Ошибки доступа затрагивают конкретные функции или ресурсы, но не весь сервис."
}

Пример 8 (THREADING_DEADLOCK)

Логи:
1. Deadlock detected waiting for mutex lock_0x7f3a
2. lock ordering violation cyclic dependency
3. java.lang.IllegalMonitorStateException potential deadlock
4. asyncio deadlock all tasks awaiting future
5. postgresql deadlock_detected Process 123 waits ShareLock

Ответ:
{
  "priority_band": "P2",
  "rationale_ru": "Дедлоки могут остановить некоторые потоки или транзакции, снижая пропускную способность, но система не падает полностью."
}

Пример 9 (SLOW_QUERY_DEGRADED)

Логи:
1. WARNING: Query took 5 seconds to complete (slow)
2. Performance degradation: database query slower than usual
3. Query execution time exceeded threshold: 3.2s (normal: 0.1s)
4. Slow query detected: SELECT * FROM logs (took 8 seconds)
5. Database response time increased to 200ms (normal: 50ms)

Ответ:
{
  "priority_band": "P3",
  "rationale_ru": "Медленные запросы ухудшают производительность, но сервис остаётся доступным; критичность низкая."
}

Пример 10 (RETRYABLE_NETWORK_GLITCH)

Логи:
1. Network glitch: retrying request (attempt 2/3)
2. Temporary DNS resolution error, retrying...
3. Connection reset by peer, reconnecting (will retry)
4. Ephemeral network issue: retry request
5. curl: Happy eyeballs race lost IPv6 glitch falling back IPv4 ok

Ответ:
{
  "priority_band": "P3",
  "rationale_ru": "Временные сетевые сбои, автоматически ретраятся, не требуют вмешательства."
}

Пример 11 (CACHE_HIGH_MISS_RATE)

Логи:
1. Cache hit rate dropped to 65% (below threshold)
2. Warning: cache miss rate increased to 40%
3. Redis cache effectiveness degraded: hit rate 55%
4. High cache miss ratio: 50% of requests go to database
5. Cache efficiency warning: hit rate dropped 20% last hour

Ответ:
{
  "priority_band": "P4",
  "rationale_ru": "Информационное сообщение о снижении эффективности кэша, не требует немедленной реакции."
}

Пример 12 (API_RATE_LIMIT_WARNING)

Логи:
1. API rate limit 80% used: 8000/10000 requests remaining
2. Rate limit warning: approaching daily quota (85% used)
3. API throttling may be applied soon: 90% of daily limit consumed
4. Rate limit: 3 retries remaining before throttling
5. X-RateLimit-Remaining: 120 nearing exhaustion

Ответ:
{
  "priority_band": "P4",
  "rationale_ru": "Предупреждение о приближении лимита API, не влияет на работу в данный момент."
}

Теперь твоя очередь. Ниже приведены реальные логи ошибок из одного кластера. Определи для них priority_band и rationale_ru.
"""
    merged: list[dict[str, Any]] = []
    for n in sorted(names, key=lambda x: _cid(x["cluster_id"])):
        cid = _cid(n["cluster_id"])
        row = by_id.get(cid, {"count": 0, "rule_score": 0.0})
        title_ru = str(n.get("title_ru", "")).strip()
        description_ru = str(n.get("description_ru", "")).strip()
        count = int(row.get("count", 0))
        rule_score = float(row.get("rule_score", 0.0))
        ex = [str(t).strip() for t in samples.get(cid, []) if str(t).strip()]
        if not ex:
            ex = [title_ru or description_ru or "(нет текстовых примеров логов — опирайся на название и описание)"]
        user = _format_priority_cluster_user_message(
            ex,
            title_ru=title_ru,
            description_ru=description_ru,
            count=count,
            rule_score=rule_score,
        )
        out = ollama_chat_json(
            base_url=ollama_base,
            model=ollama_model,
            system=system,
            user=user,
        )
        cand = _coerce_ollama_priority_dict(out)
        band = str(cand.get("priority_band", "")).strip().upper() if cand else ""
        rationale = str(cand.get("rationale_ru", "")).strip() if cand else ""
        if cand is not None and band in _VALID_PRIORITY_BANDS and rationale:
            merged.append(
                {
                    "cluster_id": cid,
                    "priority_band": band,
                    "rationale_ru": rationale,
                }
            )
        else:
            merged.append(
                {
                    "cluster_id": cid,
                    "priority_band": "P3",
                    "rationale_ru": (
                        "Ответ LLM не содержал валидный priority_band (P0–P4) и rationale_ru; "
                        "присвоен нейтральный P3 для последующей ручной проверки."
                    ),
                }
            )
    return merged
