import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import grouped_split_indices, load_gtsrb
from src.fly_model import FlyMushroomBody
from src.preprocessing import OmmatidiaPreprocessor
from src.run_utils import make_logistic_regression, save_isolated_run


def _make_mbon_logreg(max_iter: int = 500):
    return make_pipeline(StandardScaler(with_mean=False), make_logistic_regression(alpha=2.0, max_iter=max_iter))


def _run_sparsity_sweep(
    X_sub_tr: np.ndarray,
    y_sub_tr: np.ndarray,
    X_sub_val: np.ndarray,
    y_sub_val: np.ndarray,
    X_tr_fly: np.ndarray,
    y_tr: np.ndarray,
    X_te_fly: np.ndarray,
    y_te: np.ndarray,
    sparsity_levels: List[float],
    use_spiking: bool,
):
    label = "Spiking LIF" if use_spiking else "Rate MB k-WTA"
    val_accs: List[float] = []
    for sp in sparsity_levels:
        fb = FlyMushroomBody(
            input_dim=X_tr_fly.shape[1],
            n_kc=8000,
            k_in=24,
            sparsity=sp,
            use_spiking=use_spiking,
            n_steps=20,
        )
        clf = _make_mbon_logreg(max_iter=500)
        clf.fit(fb.encode(X_sub_tr), y_sub_tr)
        acc = float(accuracy_score(y_sub_val, clf.predict(fb.encode(X_sub_val))))
        val_accs.append(acc)
        print(f"  [{label}] Sparsity={sp:.2f} -> Val Accuracy: {acc:.4f}")

    best_sp = sparsity_levels[int(np.argmax(val_accs))]
    best_fb = FlyMushroomBody(
        input_dim=X_tr_fly.shape[1],
        n_kc=8000,
        k_in=24,
        sparsity=best_sp,
        use_spiking=use_spiking,
        n_steps=20,
    )
    best_clf = _make_mbon_logreg(max_iter=500)
    best_clf.fit(best_fb.encode(X_tr_fly), y_tr)
    best_test_acc = float(accuracy_score(y_te, best_clf.predict(best_fb.encode(X_te_fly))))
    print(f"  [{label}] Best sparsity по Val = {best_sp:.2f} -> однократная оценка на Test: {best_test_acc:.4f}")
    return val_accs, best_sp, best_test_acc


def add_gaussian_noise(images: List[Image.Image], std: float, seed: int = 42) -> List[Image.Image]:
    if std <= 0.0:
        return images
    rng = np.random.default_rng(seed)
    noisy: List[Image.Image] = []
    for img in images:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, std, size=arr.shape), 0.0, 1.0)
        noisy.append(Image.fromarray((arr * 255).astype(np.uint8)))
    return noisy


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[Ablation] Загрузка 10 классов GTSRB...")
    X_tr_imgs, y_tr, X_te_imgs, y_te, _, groups = load_gtsrb(subset_10=True, return_groups=True)
    prep = OmmatidiaPreprocessor(image_size=28)

    X_tr_raw = prep.transform_raw(X_tr_imgs)
    X_tr_fly = prep.transform_fly(X_tr_imgs)

    raw_clf = make_pipeline(StandardScaler(), make_logistic_regression(alpha=2.0, max_iter=500))
    raw_clf.fit(X_tr_raw, y_tr)

    fly_rate = FlyMushroomBody(input_dim=X_tr_fly.shape[1], n_kc=8000, k_in=24, sparsity=0.05, use_spiking=False)
    Z_tr_rate = fly_rate.encode(X_tr_fly)
    rate_clf = _make_mbon_logreg(max_iter=500)
    rate_clf.fit(Z_tr_rate, y_tr)

    fly_snn = FlyMushroomBody(input_dim=X_tr_fly.shape[1], n_kc=8000, k_in=24, sparsity=0.05, use_spiking=True, n_steps=20)
    Z_tr_snn = fly_snn.encode(X_tr_fly)
    snn_clf = _make_mbon_logreg(max_iter=500)
    snn_clf.fit(Z_tr_snn, y_tr)

    noise_levels = [0.0, 0.05, 0.10, 0.20, 0.30]
    curves: Dict[str, List[float]] = {
        "Raw Pixels (LogReg)": [],
        "Fly Brain (MB k-WTA)": [],
        "Fly Brain (Spiking LIF)": [],
    }

    for std in noise_levels:
        noisy_te = add_gaussian_noise(X_te_imgs, std=std)
        X_te_raw = prep.transform_raw(noisy_te)
        X_te_fly = prep.transform_fly(noisy_te)

        acc_raw = float(accuracy_score(y_te, raw_clf.predict(X_te_raw)))
        acc_rate = float(accuracy_score(y_te, rate_clf.predict(fly_rate.encode(X_te_fly))))
        acc_snn = float(accuracy_score(y_te, snn_clf.predict(fly_snn.encode(X_te_fly))))

        curves["Raw Pixels (LogReg)"].append(acc_raw)
        curves["Fly Brain (MB k-WTA)"].append(acc_rate)
        curves["Fly Brain (Spiking LIF)"].append(acc_snn)
        print(f"  Noise std={std:.2f} -> Raw: {acc_raw:.4f} | MB k-WTA: {acc_rate:.4f} | Spiking LIF: {acc_snn:.4f}")

    # Разбиваем train на Train (80%) и Validation (20%) для честного подбора гиперпараметров
    idx_tr, idx_val = grouped_split_indices(y_tr, groups, test_size=0.2, seed=42)
    X_sub_tr, y_sub_tr = X_tr_fly[idx_tr], y_tr[idx_tr]
    X_sub_val, y_sub_val = X_tr_fly[idx_val], y_tr[idx_val]

    # Подбор разреженности k-WTA строго на Validation (отдельно для rate-based и spiking LIF)!
    sparsity_levels = [0.01, 0.03, 0.05, 0.10, 0.20]
    X_te_fly_clean = prep.transform_fly(X_te_imgs)
    rate_val_accs, rate_best_sp, rate_best_test_acc = _run_sparsity_sweep(
        X_sub_tr, y_sub_tr, X_sub_val, y_sub_val, X_tr_fly, y_tr, X_te_fly_clean, y_te, sparsity_levels, use_spiking=False
    )
    snn_val_accs, snn_best_sp, snn_best_test_acc = _run_sparsity_sweep(
        X_sub_tr, y_sub_tr, X_sub_val, y_sub_val, X_tr_fly, y_tr, X_te_fly_clean, y_te, sparsity_levels, use_spiking=True
    )

    # Графики абляций
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, vals in curves.items():
        ax1.plot(noise_levels, vals, marker="o", linewidth=2, label=name)
    ax1.set_title("Устойчивость к гауссову шуму на знаках")
    ax1.set_xlabel("Noise std")
    ax1.set_ylabel("Test Accuracy")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot([s * 100 for s in sparsity_levels], rate_val_accs, marker="s", color="#55A868", linewidth=2, label="Val (Rate k-WTA)")
    ax2.plot([s * 100 for s in sparsity_levels], snn_val_accs, marker="^", color="#4C72B0", linewidth=2, label="Val (Spiking LIF)")
    ax2.scatter([rate_best_sp * 100], [rate_best_test_acc], color="#C44E52", s=80, zorder=5, label=f"Rate Test ({rate_best_test_acc:.3f})")
    ax2.scatter([snn_best_sp * 100], [snn_best_test_acc], color="#8172B3", s=80, zorder=5, label=f"Spiking Test ({snn_best_test_acc:.3f})")
    ax2.set_title("Подбор разреженности APL (k-WTA) на Validation")
    ax2.set_xlabel("Доля активных Kenyon Cells (%)")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(results_dir / "ablation_study.png", dpi=150)
    plt.close(fig)

    ablation_payload = {
        "noise_levels": noise_levels,
        "noise_curves": curves,
        "sparsity_levels": sparsity_levels,
        "sparsity_val_accuracy": rate_val_accs,
        "best_sparsity": rate_best_sp,
        "best_test_accuracy": rate_best_test_acc,
        "rate_sparsity_val_accuracy": rate_val_accs,
        "rate_best_sparsity": rate_best_sp,
        "rate_best_test_accuracy": rate_best_test_acc,
        "spiking_sparsity_val_accuracy": snn_val_accs,
        "spiking_best_sparsity": snn_best_sp,
        "spiking_best_test_accuracy": snn_best_test_acc,
    }
    with open(results_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(ablation_payload, f, ensure_ascii=False, indent=2)
    save_isolated_run(
        "ablation",
        config={"script": "src.ablation", "dataset": "gtsrb_subset_10", "seed": 42},
        metrics=ablation_payload,
        results_dir=results_dir,
    )
    print("Абляционные эксперименты сохранены в results/ablation_study.png и results/ablation.json")


if __name__ == "__main__":
    main()
