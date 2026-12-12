import argparse
import json
import time
from pathlib import Path
from typing import Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baseline import evaluate_cnn_baseline, evaluate_raw_linear_baseline
from src.dataset import load_gtsrb
from src.fly_model import FlyMushroomBody
from src.preprocessing import OmmatidiaPreprocessor
from src.run_utils import make_logistic_regression, save_isolated_run


def plot_comparison(results: Dict[str, Dict[str, float]], out_path: Path) -> None:
    models = list(results.keys())
    accs = [results[m]["accuracy"] for m in models]
    f1s = [results[m]["macro_f1"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#4C72B0")
    b2 = ax.bar(x + width / 2, f1s, width, label="Macro F1", color="#55A868")

    ax.set_ylabel("Score")
    ax.set_title("Сравнение моделей распознавания дорожных знаков")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Dict[int, str],
    out_path: Path,
) -> None:
    labels = sorted(class_names.keys())
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    names = [class_names[i] for i in labels]

    fig_size = max(8, len(labels) * 0.4)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=len(labels) <= 15,
        fmt=".2f",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        ax=ax,
    )
    ax.set_xlabel("Предсказание (MBON)")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок модели мозга дрозофилы")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_brain_tsne(
    Z: np.ndarray,
    y: np.ndarray,
    class_names: Dict[int, str],
    out_path: Path,
    max_points: int = 1500,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    if len(Z) > max_points:
        idx = rng.choice(len(Z), size=max_points, replace=False)
        Z_sub, y_sub = Z[idx], y[idx]
    else:
        Z_sub, y_sub = Z, y

    n_pca = min(50, Z_sub.shape[1], Z_sub.shape[0] - 1)
    Z_pca = PCA(n_components=n_pca, random_state=seed).fit_transform(Z_sub)
    emb = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca").fit_transform(Z_pca)

    fig, ax = plt.subplots(figsize=(9, 7))
    unique_labels = np.unique(y_sub)
    cmap = plt.get_cmap("tab20" if len(unique_labels) <= 20 else "hsv")

    for i, lbl in enumerate(unique_labels):
        mask = y_sub == lbl
        ax.scatter(
            emb[mask, 0],
            emb[mask, 1],
            s=14,
            alpha=0.75,
            color=cmap(i / max(1, len(unique_labels) - 1)),
            label=class_names.get(int(lbl), str(lbl)),
        )

    ax.set_title("t-SNE активаций Kenyon Cells мозга мухи на дорожных знаках")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    if len(unique_labels) <= 15:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MVP: Мозг дрозофилы для распознавания дорожных знаков")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--subset-10", action="store_true", help="Использовать 10 классов вместо всех 43")
    parser.add_argument("--image-size", type=int, default=28, help="Размер сетчатки (омматидиев)")
    parser.add_argument("--n-kc", type=int, default=8000, help="Число нейронов Kenyon Cells")
    parser.add_argument("--k-in", type=int, default=24, help="Число связей на 1 KC")
    parser.add_argument("--sparsity", type=float, default=0.05, help="Доля активных KC (k-WTA)")
    parser.add_argument("--run-spiking", action="store_true", help="Также прогнать спайковый LIF-режим")
    parser.add_argument("--skip-cnn", action="store_true", help="Пропустить обучение CNN-бейзлайна")
    parser.add_argument("--cnn-epochs", type=int, default=8)
    args = parser.parse_args()

    results_dir = Path("results")
    models_dir = Path("models")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Загрузка датасета GTSRB...")
    t0 = time.time()
    X_train_imgs, y_train, X_test_imgs, y_test, class_names = load_gtsrb(
        data_dir=args.data_dir,
        subset_10=args.subset_10,
    )
    print(
        f"  Train: {len(X_train_imgs)} изображений, Test: {len(X_test_imgs)} изображений, "
        f"Классов: {len(class_names)} ({time.time() - t0:.1f}s)"
    )

    print("[2/5] Предобработка под фасеточное зрение (омматидии + RGB + ON/OFF)...")
    prep = OmmatidiaPreprocessor(image_size=args.image_size)
    X_train_fly = prep.transform_fly(X_train_imgs)
    X_test_fly = prep.transform_fly(X_test_imgs)
    X_train_raw = prep.transform_raw(X_train_imgs)
    X_test_raw = prep.transform_raw(X_test_imgs)

    all_metrics: Dict[str, Dict[str, float]] = {}

    print("[3/5] Бейзлайн 1: LogisticRegression на сырых пикселях...")
    raw_metrics = evaluate_raw_linear_baseline(X_train_raw, y_train, X_test_raw, y_test)
    all_metrics["Raw Pixels (LogReg)"] = raw_metrics
    print(f"  -> Accuracy: {raw_metrics['accuracy']:.4f}, Macro F1: {raw_metrics['macro_f1']:.4f}")

    print(f"[4/5] Модель мозга мухи (FlyMushroomBody: n_kc={args.n_kc}, sparsity={args.sparsity})...")
    t1 = time.time()
    fly_brain = FlyMushroomBody(
        input_dim=X_train_fly.shape[1],
        n_kc=args.n_kc,
        k_in=args.k_in,
        sparsity=args.sparsity,
        use_spiking=False,
    )
    Z_train = fly_brain.encode(X_train_fly)
    Z_test = fly_brain.encode(X_test_fly)

    mbon_clf = make_pipeline(
        StandardScaler(with_mean=False),
        make_logistic_regression(alpha=2.0, max_iter=500),
    )
    mbon_clf.fit(Z_train, y_train)
    fly_preds = mbon_clf.predict(Z_test)
    fly_metrics = {
        "accuracy": float(accuracy_score(y_test, fly_preds)),
        "macro_f1": float(f1_score(y_test, fly_preds, average="macro")),
    }
    all_metrics["Fly Brain (MB k-WTA)"] = fly_metrics
    print(
        f"  -> Accuracy: {fly_metrics['accuracy']:.4f}, Macro F1: {fly_metrics['macro_f1']:.4f} "
        f"({time.time() - t1:.1f}s)"
    )

    if args.run_spiking:
        print("  -> Доп. прогон в спайковом режиме (LIF + Bernoulli rate coding)...")
        fly_snn = FlyMushroomBody(
            input_dim=X_train_fly.shape[1],
            n_kc=args.n_kc,
            k_in=args.k_in,
            sparsity=args.sparsity,
            use_spiking=True,
            n_steps=20,
        )
        Z_train_snn = fly_snn.encode(X_train_fly)
        Z_test_snn = fly_snn.encode(X_test_fly)
        snn_clf = make_pipeline(
            StandardScaler(with_mean=False),
            make_logistic_regression(alpha=2.0, max_iter=500),
        )
        snn_clf.fit(Z_train_snn, y_train)
        snn_preds = snn_clf.predict(Z_test_snn)
        snn_metrics = {
            "accuracy": float(accuracy_score(y_test, snn_preds)),
            "macro_f1": float(f1_score(y_test, snn_preds, average="macro")),
        }
        all_metrics["Fly Brain (Spiking LIF)"] = snn_metrics
        print(f"     Spiking Accuracy: {snn_metrics['accuracy']:.4f}, Macro F1: {snn_metrics['macro_f1']:.4f}")

    if not args.skip_cnn:
        print("[5/5] Бейзлайн 2: SimpleCNN...")
        X_train_cnn = prep.transform_cnn(X_train_imgs)
        X_test_cnn = prep.transform_cnn(X_test_imgs)
        cnn_metrics = evaluate_cnn_baseline(
            X_train_cnn,
            y_train,
            X_test_cnn,
            y_test,
            num_classes=len(class_names),
            epochs=args.cnn_epochs,
        )
        all_metrics["SimpleCNN (ref)"] = cnn_metrics
        print(f"  -> Accuracy: {cnn_metrics['accuracy']:.4f}, Macro F1: {cnn_metrics['macro_f1']:.4f}")

    # Сохраняем модель и графики (если включён спайковый режим — основным бандлом сохраняем спайковую модель)
    active_brain = fly_snn if args.run_spiking else fly_brain
    active_clf = snn_clf if args.run_spiking else mbon_clf
    active_name = "Fly Brain (Spiking LIF)" if args.run_spiking else "Fly Brain (MB k-WTA)"
    run_config = {
        "script": "src.train_eval",
        "dataset": "gtsrb_subset_10" if args.subset_10 else "gtsrb_full",
        "args": vars(args),
        "num_classes": len(class_names),
        "train_count": len(X_train_imgs),
        "test_count": len(X_test_imgs),
    }
    bundle = {
        "preprocessor": prep,
        "fly_brain": active_brain,
        "mbon_clf": active_clf,
        "class_names": class_names,
        "config": run_config,
        "metrics": {"name": active_name, **all_metrics[active_name]},
    }
    joblib.dump(bundle, models_dir / "fly_brain_bundle.joblib")
    if args.run_spiking:
        joblib.dump(
            {
                "preprocessor": prep,
                "fly_brain": fly_brain,
                "mbon_clf": mbon_clf,
                "class_names": class_names,
                "config": run_config,
                "metrics": {"name": "Fly Brain (MB k-WTA)", **fly_metrics},
            },
            models_dir / "fly_brain_rate_bundle.joblib",
        )

    run_dir = save_isolated_run("gtsrb_eval", config=run_config, metrics=all_metrics, results_dir=results_dir)
    run_config["run_id"] = run_dir.name
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    with open(results_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    plot_comparison(all_metrics, results_dir / "comparison.png")
    plot_confusion(y_test, snn_preds if args.run_spiking else fly_preds, class_names, results_dir / "confusion_matrix.png")
    plot_brain_tsne(Z_test_snn if args.run_spiking else Z_test, y_test, class_names, results_dir / "kc_activations_tsne.png")

    print("\nГотово! Результаты сохранены в results/ и models/fly_brain_bundle.joblib")


if __name__ == "__main__":
    main()
