================================================================================
  Автоматизированная система формирования баг-репортов на основе логов Sentry
  (sentry-ml-bug-reporter)
================================================================================

Назначение
----------
Система забирает issues из Sentry по REST API, группирует похожие логи в embedding-
пространстве (дообученный SBERT), присваивает имя и приоритет (эвристики + Ollama),
создаёт и обновляет задачи в Jira Cloud. События в Sentry поступают из вашего
приложения через Sentry SDK; репозиторий их не отправляет.

Что делать в системе (порядок работы)
-------------------------------------
  Разовая подготовка (один раз):
    1. Клонировать репозиторий, venv, pip install -r requirements.txt
    2. cp .env.example .env — заполнить Sentry, Jira, JIRA_ML_CLUSTER_FIELD
    3. Убедиться, что в репозитории есть models/sbert_finetuned_v5
       и data/ml_cluster_loop/state.baseline.json

  Повторяющийся цикл (каждая итерация улучшения модели):

    Шаг 1. Разметка для дообучения
      Собрать Excel с двумя колонками:
        название_ошибки  — сырой текст лога из Sentry (как в title issue)
        эталонный_класс  — имя типа ошибки (старый или новый класс)
      В один файл лучше класть и старые, и новые примеры. Откуда брать строки:
        - вручную по логам из Sentry / Jira;
        - из комментариев в задаче «Дообучение модели» (цикл их пишет для новых кластеров);
        - экспорт после прогона цикла (сверить классы и поправить).

    Шаг 2. Дообучить модель
      PYTHONPATH=src python -m finetune.finetune_from_assignments_xlsx \\
        --xlsx path/to/labels.xlsx \\
        --base-model models/sbert_finetuned_v5 \\
        --state-dir data/ml_cluster_loop \\
        --epochs 3
      Результат: models/sbert_finetuned_v6 (следующий номер в models/versions.json)
      и обновлённый data/ml_cluster_loop/state.json под новую модель.
      --state-dir должен совпадать с ML_CLUSTER_STATE_DIR в .env.

    Шаг 3. Запустить цикл (Sentry → кластеризация → Jira)
      PYTHONPATH=src python -m integrations.ml_cluster_loop \\
        --pull-every 300 \\
        --sentry-stats-period 1h \\
        --purpose-tag <ваш_тег_в_Sentry> \\
        --no-sentry-level-filter \\
        --model models/sbert_finetuned_v6 \\
        --distance-threshold 0.20
      Цикл крутится постоянно: забирает новые issues, кластеризует, создаёт/обновляет Jira.
      После накопления новых логов — снова шаг A → B → C (v7, v8, …).

  Подробности по файлам в data/: data/signature_benchmarks/README.txt

Структура репозитория
---------------------
  src/integrations/     — Sentry, Jira, цикл ml_cluster_loop
  src/finetune/         — дообучение SBERT (CoSENT) из Excel с разметкой
  src/prioritization/   — именование и приоритет P0–P4 (Ollama) для цикла
  src/clean_log_hybrid.py — нормализация текста логов для цикла и дообучения
  models/               — чекпоинты sbert_finetuned_v*
  data/                 — см. data/signature_benchmarks/README.txt (файлы, цикл, finetune)
  data/ml_cluster_loop/ — state.baseline.json и рабочий state.json

Быстрый старт
-------------
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  cp .env.example .env

Основной режим (непрерывный цикл Sentry → Jira):

  PYTHONPATH=src python -m integrations.ml_cluster_loop \\
    --pull-every 300 \\
    --sentry-stats-period 1h \\
    --purpose-tag <ваш_тег_в_Sentry> \\
    --no-sentry-level-filter \\
    --model models/sbert_finetuned_v5 \\
    --distance-threshold 0.20

  Реестр кластеров: data/ml_cluster_loop/state.json
  При первом запуске копируется из state.baseline.json (см. data/ml_cluster_loop/README.txt).
  После каждого тика state сохраняется (новые классы, обновление центроидов, seen Sentry id).
  Каталог state: ML_CLUSTER_STATE_DIR (например data/apropbation/…/ или data/ml_cluster_loop).

Дообучение модели (Excel: название_ошибки, эталонный_класс)
-----------------------------------------------------------
  PYTHONPATH=src python -m finetune.finetune_from_assignments_xlsx \\
    --xlsx path/to/labels.xlsx \\
    --base-model models/sbert_finetuned_v5 \\
    --state-dir data/apropbation/your_run \\
    --epochs 3

  После обучения автоматически пересобирается state.json в --state-dir (центроиды — новая
  модель; jira_key и seen_sentry_ids переносятся из старого state). Отключить: --no-rebuild-state.

  Затем в цикле: --model models/sbert_finetuned_v6 и тот же ML_CLUSTER_STATE_DIR.

Переменные окружения (основные)
-------------------------------
  SENTRY_DSN, SENTRY_AUTH_TOKEN, SENTRY_ORG
  JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN, JIRA_PROJECT_KEY
  JIRA_ML_CLUSTER_FIELD — custom field для ключа кластера (customfield_XXXXX)

  Цикл ml_cluster_loop (см. .env.example):
  ML_CLUSTER_PULL_EVERY, ML_CLUSTER_SENTRY_STATS_PERIOD, ML_CLUSTER_SENTRY_QUERY
  ML_CLUSTER_PURPOSE_TAG, ML_CLUSTER_DISTANCE_THRESHOLD, ML_CLUSTER_STATE_DIR
  ML_CLUSTER_MODEL, ML_CLUSTER_JIRA_WORKERS

  OLLAMA_HOST, OLLAMA_MODEL — для имён и приоритетов (при недоступности — fallback)

Отбор событий в Sentry
----------------------
  В API попадают только issues, подходящие под строку поиска (query).
  Задайте ML_CLUSTER_SENTRY_QUERY или --query под свой проект (project, environment,
  release, теги). По умолчанию к query дописывается level:[warning error fatal];
  отключение: --no-sentry-level-filter или ML_CLUSTER_SENTRY_NO_LEVEL_FILTER=1.

Интеграции
----------
  Sentry — REST API issues (integrations/sentry_fetch_window.py).
  Jira Cloud — REST API v3 (integrations/jira_client.py, jira_ext.py).

Состав репозитория
------------------
  src/ — продакшен-код (цикл, finetune, Jira/Sentry, Ollama).
  models/sbert_finetuned_v5/ — рабочая модель (~450 МБ); models/versions.json — реестр версий.
  data/ml_cluster_loop/state.baseline.json — стартовый реестр кластеров (36 классов).
  data/hybrid_signature_benchmarks/ — эталонный CSV для разметки/бенчмарка (опционально).
  data/signature_benchmarks/README.txt — подробный runbook цикла A→B→C.
  Локально создаётся data/ml_cluster_loop/state.json (в .gitignore).

Требования
----------
  Python 3.10+, зависимости: requirements.txt
  Локально: Ollama (опционально, есть fallback без LLM).
