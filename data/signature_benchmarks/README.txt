================================================================================
  Данные проекта (data/) — справочник файлов и запуск
================================================================================

Каталог data/ хранит эталонные логи для обучения/справки и реестр кластеров
для прод-цикла ml_cluster_loop. Модели SBERT лежат отдельно: models/sbert_finetuned_v*.

--------------------------------------------------------------------------------
Файлы и каталоги
--------------------------------------------------------------------------------

data/hybrid_signature_benchmarks/hybrid_logs_5000.csv
  Синтетический бенчмарк ~5000 строк для гибридного пайплайна.
  Колонки: title (сырой лог), ground_truth (тип ошибки, напр. SIG_MERGE_0, AUTH_TOKEN),
  criticality, метки сценариев (pairing, signature_key и др.).
  Нужен НЕ для ежедневного цикла, а опционально:
    - справочник типов ошибок;
    - bootstrap пустого state (--bootstrap-csv), если реестр ещё не создан.
  Нормализация при использовании: clean_log_hybrid (как в проде).

data/ml_cluster_loop/state.baseline.json
  Стартовый реестр центроидов под models/sbert_finetuned_v5 (36 эталонных классов).
  class_key — имя типа ошибки (напр. API_RATE_LIMIT_WARNING), centroid — вектор SBERT,
  jira_key в baseline пустой (задачи создаёт цикл).
  Коммитится в git. При первом запуске цикла копируется в state.json, если того нет.

data/ml_cluster_loop/state.json
  Рабочий реестр во время апробации: центроиды, привязка class_key → jira_key,
  seen_sentry_ids (какие Sentry issues уже обработаны), next_id для новых cluster_NNN.
  Обновляется каждым тиком ml_cluster_loop и после дообучения (пересборка центроидов).
  В git не коммитится (.gitignore). Сброс: удалить файл и перезапустить цикл
  (снова скопируется baseline) или пересобрать после finetune (см. ниже).

data/apropbation/<ваш_прогон>/state.json  (пример пути)
  То же, что state.json, но отдельный каталог для эксперимента апробации.
  Задаётся через ML_CLUSTER_STATE_DIR или --state-dir при finetune / в .env.

models/sbert_finetuned_v5, models/sbert_finetuned_v6, …
  Не в data/, но связаны: чекпоинты SentenceTransformer после дообучения.
  Журнал версий: models/versions.json.

models/versions.json
  История дообучений: номер версии, путь, параметры, путь к пересобранному state.

--------------------------------------------------------------------------------
Запуск прод-цикла (Sentry → SBERT → Jira)
--------------------------------------------------------------------------------

1. Окружение (из корня репозитория):
     python3 -m venv .venv && source .venv/bin/activate
     pip install -r requirements.txt
     cp .env.example .env
   Заполнить .env (обязательно):
     SENTRY_DSN, SENTRY_AUTH_TOKEN, SENTRY_ORG
     JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN, JIRA_PROJECT_KEY
     JIRA_ML_CLUSTER_FIELD=customfield_XXXXX   (поле ML Cluster Key в Jira)
     ML_CLUSTER_STATE_DIR=data/ml_cluster_loop   (или свой каталог апробации)
   Желательно:
     OLLAMA_HOST, OLLAMA_MODEL   (имена и приоритеты; иначе fallback)

2. В приложении события в Sentry должны попадать под ваш query, например тег
   vk_purpose:ml_cluster (см. ML_CLUSTER_PURPOSE_TAG / --purpose-tag).

3. Запуск цикла:
     PYTHONPATH=src python -m integrations.ml_cluster_loop \
       --pull-every 300 \
       --sentry-stats-period 1h \
       --purpose-tag ml_cluster \
       --no-sentry-level-filter \
       --model models/sbert_finetuned_v5 \
       --distance-threshold 0.20

   Что происходит каждые pull-every секунд:
     - забор новых issues из Sentry;
     - clean_log_hybrid + эмбеддинг моделью --model;
     - сопоставление с state.json (близкий класс → дописать в Jira, далекий → новый кластер);
     - Ollama: название и P0–P4 для новых кластеров;
     - сохранение state.json.

4. Первый запуск без state.json:
     копируется data/ml_cluster_loop/state.baseline.json → state.json.
   Опционально заполнить реестр из бенчмарка (если classes пустой):
     --bootstrap-csv data/hybrid_signature_benchmarks/hybrid_logs_5000.csv

5. После смены модели (v5 → v6) обязательно:
     - указать --model models/sbert_finetuned_v6 (или ML_CLUSTER_MODEL);
     - пересобрать state под новую модель (см. дообучение) — иначе старые центроиды
       считались другой моделью.

--------------------------------------------------------------------------------
Дообучение SBERT
--------------------------------------------------------------------------------

Нужно:
  - Excel с колонками: название_ошибки, эталонный_класс
    (сырой title и класс; можно старые + новые классы в одном файле);
  - базовая модель: models/sbert_finetuned_v5 (или текущая лучшая);
  - те же зависимости, что для цикла (torch, sentence-transformers, openpyxl).

Команда:
  PYTHONPATH=src python -m finetune.finetune_from_assignments_xlsx \
    --xlsx path/to/your_labels.xlsx \
    --base-model models/sbert_finetuned_v5 \
    --state-dir data/ml_cluster_loop \
    --epochs 3 \
    --batch-size 16 \
    --learning-rate 1e-5

  --state-dir — куда записать обновлённый state.json (обычно тот же каталог,
  что ML_CLUSTER_STATE_DIR в .env).

После обучения автоматически:
  - сохраняется models/sbert_finetuned_vN (N из version_manager);
  - пересобирается state.json в --state-dir: центроиды по Excel + новая модель,
    jira_key и seen_sentry_ids переносятся из старого state (если был).

Флаги:
  --no-rebuild-state     — только модель, не трогать state.json
  --fresh-state          — новый state без переноса jira/seen
  --state-max-per-class  — сколько строк на класс для центроида (по умолчанию 200)

Дальше снова запустить цикл с новой моделью:
  PYTHONPATH=src python -m integrations.ml_cluster_loop \
    --model models/sbert_finetuned_v6 \
    ...

--------------------------------------------------------------------------------
Что делать в системе (пошагово)
--------------------------------------------------------------------------------

  ┌─────────────────────────────────────────────────────────────────┐
  │  A. Разметка (Excel)                                            │
  │  B. Дообучение (finetune_from_assignments_xlsx)                 │
  │  C. Прод-цикл (ml_cluster_loop)                                 │
  │  → новые логи в Sentry → снова A → B → C                        │
  └─────────────────────────────────────────────────────────────────┘

  1. Сделать разметку для дообучения
  --------------------------------
  Файл: labels.xlsx (имя любое), лист с колонками:

    | название_ошибки                              | эталонный_класс        |
    |----------------------------------------------|------------------------|
    | [2026-05-12] TRACE:… \| Connection refused…  | DB_CONNECTION          |
    | [2026-05-12] TRACE:… \| 403 Forbidden CSRF…   | AUTH_TOKEN             |

  - название_ошибки — как в Sentry (title), без правки clean_log.
  - эталонный_класс — стабильное имя класса; для новых ошибок придумать новое
    или взять ближайший существующий из state.baseline / Jira.
  - Чем больше разных примеров на класс, тем лучше (десятки строк на тип).

  2. Дообучить модель
  -------------------
  PYTHONPATH=src python -m finetune.finetune_from_assignments_xlsx \
    --xlsx path/to/labels.xlsx \
    --base-model models/sbert_finetuned_v5 \
    --state-dir data/ml_cluster_loop \
    --epochs 3

  Получите:
    models/sbert_finetuned_v6  (или следующий N)
    data/ml_cluster_loop/state.json — центроиды пересчитаны под v6

  В .env задайте (если ещё не задано):
    ML_CLUSTER_STATE_DIR=data/ml_cluster_loop
    ML_CLUSTER_MODEL=models/sbert_finetuned_v6

  3. Запустить цикл
  -----------------
  PYTHONPATH=src python -m integrations.ml_cluster_loop \
    --pull-every 300 \
    --sentry-stats-period 1h \
    --purpose-tag ml_cluster \
    --no-sentry-level-filter \
    --model models/sbert_finetuned_v6 \
    --distance-threshold 0.20

  Остановка: Ctrl+C. Логи смотреть в консоли; задачи — в Jira.

  Дальше
  ------
  Когда накопились новые типы ошибок из Sentry — снова A (добавить строки в Excel),
  B (v6 → v7), C (цикл с --model v7). Старые строки в Excel можно не удалять.

Краткая справка по коду: README.txt в корне репозитория.
