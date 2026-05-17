"""
Дообучение SBERT по Excel с назначениями кластеров.

Ожидается лист с колонками:
  - название_ошибки — сырой title лога
  - эталонный_класс — ground_truth (36 классов в гибриде)

Обучение (CoSENT):
  - положительные пары (score=1.0): разные строки одного ``эталонный_класс``
    после ``clean_log_hybrid`` (как в ``run_hybrid_clustering_experiment``);
  - негативные пары (score=0.0): эталонный_класс A vs случайные примеры других классов.

Базовая модель по умолчанию: ``models/sbert_finetuned_v5``. Следующая версия
записывается через ``finetune.version_manager`` (например ``models/sbert_finetuned_v6``).

После обучения по умолчанию пересобирается ``state.json`` для ``ml_cluster_loop``
(путь: ``--state-dir`` или env ``ML_CLUSTER_STATE_DIR``): центроиды — новая модель,
``jira_key`` и ``seen_sentry_ids`` — из предыдущего state при ``--merge-state``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset
from sentence_transformers import InputExample, SentenceTransformer
from sentence_transformers.sentence_transformer.losses import CoSENTLoss
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.training_args import (
    SentenceTransformerTrainingArguments,
)

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from clean_log_hybrid import clean_log_hybrid
from finetune.version_manager import get_next_version, save_version_info
from integrations.registry_state_rebuild import rebuild_registry_state_from_dataframe

PROJECT_ROOT = _SRC.parent


def _norm_title(raw: str) -> str:
    c = clean_log_hybrid(str(raw))
    return c.strip() if c.strip() else str(raw).strip().lower()


def prepare_pairs_from_xlsx(
    df: pd.DataFrame,
    *,
    samples_per_class: int,
    neg_per_pos_class: int,
    train_frac: float,
    rng: np.random.RandomState,
) -> tuple[list[InputExample], list[InputExample], dict[str, Any]]:
    col_title = "название_ошибки"
    col_gt = "эталонный_класс"
    if col_title not in df.columns or col_gt not in df.columns:
        raise ValueError(f"В DataFrame нужны колонки {col_title!r}, {col_gt!r}")

    train_pairs: list[InputExample] = []
    val_pairs: list[InputExample] = []
    classes = df[col_gt].astype(str).unique().tolist()

    for gt in classes:
        titles = df[df[col_gt] == gt][col_title].astype(str).tolist()
        seen: set[str] = set()
        same_class: list[str] = []
        for t in titles:
            n = _norm_title(t)
            if n and n not in seen:
                seen.add(n)
                same_class.append(n)

        for i in range(min(len(same_class), samples_per_class)):
            for j in range(i + 1, min(i + 4, len(same_class))):
                ex = InputExample(texts=[same_class[i], same_class[j]], label=1.0)
                if rng.random() < train_frac:
                    train_pairs.append(ex)
                else:
                    val_pairs.append(ex)

        other = [c for c in classes if c != gt]
        for pos_raw in titles[:samples_per_class]:
            pos_text = _norm_title(pos_raw)
            if not pos_text:
                continue
            for _ in range(neg_per_pos_class):
                other_gt = rng.choice(other)
                neg_pool = df[df[col_gt] == other_gt][col_title].astype(str).tolist()
                if not neg_pool:
                    continue
                neg_raw = neg_pool[int(rng.randint(0, len(neg_pool)))]
                neg_text = _norm_title(neg_raw)
                if not neg_text or neg_text == pos_text:
                    continue
                ex = InputExample(texts=[pos_text, neg_text], label=0.0)
                if rng.random() < train_frac:
                    train_pairs.append(ex)
                else:
                    val_pairs.append(ex)

    meta = {
        "n_rows": int(len(df)),
        "n_classes": len(classes),
        "samples_per_class": samples_per_class,
        "neg_per_pos_class": neg_per_pos_class,
    }
    return train_pairs, val_pairs, meta


def _to_dataset(pairs: list[InputExample]) -> Dataset:
    return Dataset.from_dict(
        {
            "sentence1": [p.texts[0] for p in pairs],
            "sentence2": [p.texts[1] for p in pairs],
            "score": [float(p.label) for p in pairs],
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="CoSENT fine-tune из Excel cluster_assignments (гибрид)."
    )
    ap.add_argument(
        "--xlsx",
        type=Path,
        required=True,
        help="Excel с колонками название_ошибки, эталонный_класс",
    )
    ap.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Имя листа (по умолчанию — первый лист)",
    )
    ap.add_argument(
        "--base-model",
        type=Path,
        default=PROJECT_ROOT / "models" / "sbert_finetuned_v5",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument(
        "--samples-per-class",
        type=int,
        default=40,
        help="Сколько примеров на класс для положительных и негативных пар",
    )
    ap.add_argument(
        "--neg-per-pos-class",
        type=int,
        default=5,
        help="Сколько негативных пар на каждый позитивный блок по классу",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out-version",
        type=int,
        default=None,
        help="Явный номер версии (иначе get_next_version())",
    )
    ap.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Каталог state.json (по умолчанию ML_CLUSTER_STATE_DIR или data/ml_cluster_loop)",
    )
    ap.add_argument(
        "--no-rebuild-state",
        action="store_true",
        help="Не пересобирать state.json после дообучения",
    )
    ap.add_argument(
        "--fresh-state",
        action="store_true",
        help="Пересобрать state без переноса jira_key/seen из старого файла",
    )
    ap.add_argument(
        "--state-max-per-class",
        type=int,
        default=200,
        help="Сколько примеров на класс для центроидов в state.json",
    )
    args = ap.parse_args()

    xlsx = args.xlsx.resolve()
    if not xlsx.is_file():
        print(f"Нет файла: {xlsx}", file=sys.stderr)
        sys.exit(1)

    base = Path(args.base_model).resolve()
    if not base.is_dir():
        print(f"Нет базовой модели: {base}", file=sys.stderr)
        sys.exit(1)

    os.chdir(PROJECT_ROOT)
    df = pd.read_excel(xlsx, sheet_name=args.sheet or 0, engine="openpyxl")

    rng = np.random.RandomState(args.seed)
    train_pairs, val_pairs, pair_meta = prepare_pairs_from_xlsx(
        df,
        samples_per_class=args.samples_per_class,
        neg_per_pos_class=args.neg_per_pos_class,
        train_frac=0.9,
        rng=rng,
    )
    if not train_pairs:
        print("Пустой train после подготовки пар", file=sys.stderr)
        sys.exit(1)

    version = int(args.out_version) if args.out_version is not None else get_next_version()
    out_dir = PROJECT_ROOT / "models" / f"sbert_finetuned_v{version}"

    print("=" * 70)
    print(f"Fine-tune from XLSX → models/sbert_finetuned_v{version}")
    print("=" * 70)
    print(f"   xlsx:   {xlsx}")
    print(f"   base:   {base}")
    print(f"   train:  {len(train_pairs)}  val: {len(val_pairs)}")
    print(f"   meta:   {pair_meta}")

    model = SentenceTransformer(str(base))
    train_ds = _to_dataset(train_pairs)
    eval_ds = _to_dataset(val_pairs) if val_pairs else None

    t0 = time.perf_counter()
    t_start = time.time()
    with tempfile.TemporaryDirectory(prefix=f"st_xlsx_v{version}_") as td:
        targs = SentenceTransformerTrainingArguments(
            output_dir=td,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            save_strategy="no",
            logging_steps=max(50, len(train_pairs) // max(1, args.batch_size * 5)),
            report_to="none",
            warmup_ratio=0.1,
        )
        trainer = SentenceTransformerTrainer(
            model=model,
            args=targs,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            loss=CoSENTLoss(model),
        )
        trainer.train()
    wall = float(time.perf_counter() - t0)
    t_end = time.time()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    (out_dir / "finetune_time.json").write_text(
        json.dumps(
            {
                "train_started_at_epoch_sec": t_start,
                "train_ended_at_epoch_sec": t_end,
                "train_wall_sec": wall,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    stats: dict[str, Any] = {
        "source": "finetune_from_assignments_xlsx",
        "xlsx": str(xlsx.relative_to(PROJECT_ROOT)),
        "base_model": str(base),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "clean_log": "clean_log_hybrid",
        **pair_meta,
        "train_wall_sec": wall,
    }

    if not args.no_rebuild_state:
        state_dir = args.state_dir
        if state_dir is None:
            env_sd = os.environ.get("ML_CLUSTER_STATE_DIR", "").strip()
            state_dir = Path(env_sd) if env_sd else Path("data/ml_cluster_loop")
        if not state_dir.is_absolute():
            state_dir = PROJECT_ROOT / state_dir
        state_path = state_dir / "state.json"
        try:
            state_meta = rebuild_registry_state_from_dataframe(
                model_path=out_dir,
                state_path=state_path,
                df=df,
                max_per_class=args.state_max_per_class,
                batch_size=args.batch_size,
                merge_previous_state=not args.fresh_state,
            )
            stats.update(state_meta)
            print(
                f"\nstate.json пересобран под {out_dir.name}: {state_path.relative_to(PROJECT_ROOT)} "
                f"({state_meta.get('state_classes')} классов)"
            )
        except Exception as exc:
            print(f"\nПредупреждение: не удалось пересобрать state.json: {exc}", file=sys.stderr)

    save_version_info(version, stats=stats)
    print(f"\nГотово: {out_dir}  (wall {wall:.1f}s)")
    if not args.no_rebuild_state:
        print("В ml_cluster_loop укажите: --model", out_dir.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
