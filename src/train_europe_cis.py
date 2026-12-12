import argparse
import json
import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.dataset import grouped_split_indices, load_belgium_tsc, load_gtsrb, load_rtsd_cis
from src.fly_model import FlyMushroomBody, TorchLinearMBON
from src.preprocessing import OmmatidiaPreprocessor
from src.run_utils import save_isolated_run

STATUS_PATH = Path("results/training_status.json")


def write_status(state: str, stage: str, detail: str, progress: int) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(
        json.dumps(
            {"state": state, "stage": stage, "detail": detail, "progress": progress},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main(seed: int = 42, early_stopping_metric: str = "val_acc") -> None:
    np.random.seed(seed)
    t0 = time.time()
    write_status("running", "1/4 Загрузка датасетов Европа + СНГ", "RTSD + GTSRB + BelgiumTSC", 10)
    print("[1/4] Загрузка объединённой базы: СНГ (RTSD) + Европа (GTSRB + BelgiumTSC)...")

    X_tr_rtsd, y_tr_rtsd, X_te_rtsd, y_te_rtsd, names_rtsd, groups_rtsd = load_rtsd_cis(
        min_samples_per_class=40, max_per_class=300, seed=seed, return_groups=True
    )
    X_tr_gtsrb, y_tr_gtsrb, X_te_gtsrb, y_te_gtsrb, names_gtsrb, groups_gtsrb = load_gtsrb(
        max_train_per_class=300, max_test_per_class=100, seed=seed, return_groups=True
    )
    X_tr_be, y_tr_be, X_te_be, y_te_be, names_be, groups_be = load_belgium_tsc(
        max_per_class=250, seed=seed, return_groups=True
    )

    offset_gtsrb = len(names_rtsd)
    offset_be = offset_gtsrb + len(names_gtsrb)

    class_names: Dict[int, str] = {}
    for k, v in names_rtsd.items():
        class_names[k] = v
    for k, v in names_gtsrb.items():
        class_names[offset_gtsrb + k] = f"EU-DE {v}"
    for k, v in names_be.items():
        class_names[offset_be + k] = v

    X_train_imgs = X_tr_rtsd + X_tr_gtsrb + X_tr_be
    y_train_all = np.concatenate([y_tr_rtsd, y_tr_gtsrb + offset_gtsrb, y_tr_be + offset_be])

    X_test_imgs = X_te_rtsd + X_te_gtsrb + X_te_be
    y_test = np.concatenate([y_te_rtsd, y_te_gtsrb + offset_gtsrb, y_te_be + offset_be])

    print(
        f"  Итого: {len(class_names)} классов (СНГ: {len(names_rtsd)}, DE: {len(names_gtsrb)}, BE: {len(names_be)}) | "
        f"Train: {len(X_train_imgs)}, Test: {len(X_test_imgs)} ({time.time() - t0:.1f}s)"
    )

    write_status("running", "2/4 Предобработка (28x28 RGB + ON/OFF + Lobula)", f"{len(X_train_imgs)} train фото", 30)
    print("[2/4] Предобработка под фасеточное зрение (28x28, RGB + ON/OFF + Lobula)...")
    prep = OmmatidiaPreprocessor(image_size=28)
    X_tr_fly = prep.transform_fly(X_train_imgs)
    X_te_fly = prep.transform_fly(X_test_imgs)

    write_status("running", "3/4 Кодирование мозгом мухи (Spiking LIF)", "8000 Kenyon Cells, k-WTA=5%", 50)
    print("[3/4] Кодирование мозгом мухи (FlyMushroomBody: n_kc=8000, Spiking LIF)...")
    fly_brain = FlyMushroomBody(
        input_dim=X_tr_fly.shape[1],
        n_kc=8000,
        k_in=24,
        sparsity=0.05,
        use_spiking=True,
        n_steps=20,
        seed=seed,
    )
    Z_tr_all = fly_brain.encode(X_tr_fly)
    Z_te = fly_brain.encode(X_te_fly)

    # Выделяем Validation (15%) для early stopping без утечки в Test
    tr_r, val_r = grouped_split_indices(y_tr_rtsd, groups_rtsd, test_size=0.15, seed=seed)
    tr_g, val_g = grouped_split_indices(y_tr_gtsrb, groups_gtsrb, test_size=0.15, seed=seed)
    try:
        tr_b, val_b = grouped_split_indices(y_tr_be, groups_be, test_size=0.15, seed=seed)
    except ValueError:
        tr_b, val_b = train_test_split(
            np.arange(len(y_tr_be)), test_size=0.15, stratify=y_tr_be, random_state=seed
        )
    idx_tr = np.concatenate([tr_r, tr_g + len(y_tr_rtsd), tr_b + len(y_tr_rtsd) + len(y_tr_gtsrb)])
    idx_val = np.concatenate([val_r, val_g + len(y_tr_rtsd), val_b + len(y_tr_rtsd) + len(y_tr_gtsrb)])
    if set(np.unique(y_train_all[idx_tr])) != set(class_names) or set(np.unique(y_train_all[idx_val])) != set(class_names):
        raise ValueError("Train/validation does not cover every declared class")
    Z_tr, y_tr = Z_tr_all[idx_tr], y_train_all[idx_tr]
    Z_val, y_val = Z_tr_all[idx_val], y_train_all[idx_val]

    print("[4/4] Обучение MBON-декодера с валидацией и early stopping...")
    mbon = TorchLinearMBON(
        in_features=Z_tr.shape[1],
        num_classes=len(class_names),
        epochs=25,
        seed=seed,
        early_stopping_metric=early_stopping_metric,
    )

    def _on_epoch(ep: int, total: int, loss: float, val_score: float | None) -> None:
        pct = 60 + int(35 * ep / total)
        metric_lbl = "Val F1" if early_stopping_metric == "val_macro_f1" else "Val Acc"
        va_str = f" | {metric_lbl}: {val_score:.4f}" if val_score is not None else ""
        write_status("running", f"4/4 Обучение MBON • Эпоха {ep}/{total}", f"Loss: {loss:.4f}{va_str}", pct)

    mbon.fit(Z_tr, y_tr, X_val=Z_val, y_val=y_val, on_epoch=_on_epoch)

    preds = mbon.predict(Z_te)
    acc = float(accuracy_score(y_test, preds))
    f1_all = float(f1_score(y_test, preds, labels=sorted(class_names), average="macro", zero_division=0))
    tested_labels = sorted(set(y_test.tolist()))
    missing_test_classes = len(class_names) - len(tested_labels)
    f1_tested = float(f1_score(y_test, preds, labels=tested_labels, average="macro", zero_division=0))
    acc_cis = float(accuracy_score(y_te_rtsd, mbon.predict(Z_te[: len(y_te_rtsd)])))

    print(
        f"  -> Общая Accuracy ({len(class_names)} классов, в Test представлено {len(tested_labels)}): "
        f"{acc:.4f} | Macro F1 (all): {f1_all:.4f} | Macro F1 (tested): {f1_tested:.4f}"
    )
    print(f"  -> Отдельно на знаках СНГ/РБ (RTSD, group split): {acc_cis:.4f}")

    offsets = {
        "rtsd": 0,
        "gtsrb": offset_gtsrb,
        "belgium": offset_be,
        "rtsd_count": len(names_rtsd),
        "gtsrb_count": len(names_gtsrb),
        "belgium_count": len(names_be),
    }
    run_metrics = {
        "accuracy": acc,
        "macro_f1": f1_all,
        "macro_f1_tested": f1_tested,
        "test_covered_classes": len(tested_labels),
        "missing_test_classes": missing_test_classes,
        "rtsd_accuracy": acc_cis,
    }
    config = {
        "script": "src.train_europe_cis",
        "seed": seed,
        "early_stopping_metric": early_stopping_metric,
        "n_kc": 8000,
        "k_in": 24,
        "sparsity": 0.05,
        "use_spiking": True,
        "n_steps": 20,
        "rtsd_split": "class-complete group split by sign_id (train/val/test)",
        "validation": {"rtsd": "sign_id", "gtsrb": "track", "belgium": "track_prefix (fallback: image-level)"},
        "train_support": np.bincount(y_tr, minlength=len(class_names)).tolist(),
        "validation_support": np.bincount(y_val, minlength=len(class_names)).tolist(),
        "test_support": np.bincount(y_test, minlength=len(class_names)).tolist(),
    }

    run_key = f"Fly Brain Spiking ({len(class_names)} EU+CIS)"
    run_dir = save_isolated_run("europe_cis", config=config, metrics={run_key: run_metrics})
    config["run_id"] = run_dir.name

    Path("models").mkdir(exist_ok=True)
    joblib.dump(
        {
            "preprocessor": prep,
            "fly_brain": fly_brain,
            "mbon_clf": mbon,
            "class_names": class_names,
            "offsets": offsets,
            "config": config,
            "metrics": {"name": run_key, **run_metrics},
        },
        "models/fly_brain_bundle.joblib",
    )

    metrics_path = Path("results/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics[run_key] = run_metrics
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    Path("results/run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    write_status(
        "idle",
        f"Обучение завершено • {len(class_names)} классов (Европа + СНГ)",
        f"СНГ Accuracy: {acc_cis * 100:.2f}% | Общая: {acc * 100:.2f}% | Macro F1: {f1_all:.4f} (tested: {f1_tested:.4f})",
        100,
    )
    print("Готово! Обновлённая модель (Европа + СНГ) сохранена в models/fly_brain_bundle.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение объединённой модели Европа + СНГ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--early-stopping-metric",
        choices=["val_acc", "val_macro_f1"],
        default="val_acc",
    )
    cli_args = parser.parse_args()
    main(seed=cli_args.seed, early_stopping_metric=cli_args.early_stopping_metric)
