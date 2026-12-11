import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import load_gtsrb
from src.fly_model import FlyMushroomBody
from src.preprocessing import OmmatidiaPreprocessor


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
    X_tr_imgs, y_tr, X_te_imgs, y_te, _ = load_gtsrb(subset_10=True)
    prep = OmmatidiaPreprocessor(image_size=28)

    X_tr_raw = prep.transform_raw(X_tr_imgs)
    X_tr_fly = prep.transform_fly(X_tr_imgs)

    raw_clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=2.0, max_iter=500))
    raw_clf.fit(X_tr_raw, y_tr)

    fly_rate = FlyMushroomBody(input_dim=X_tr_fly.shape[1], n_kc=8000, k_in=24, sparsity=0.05, use_spiking=False)
    Z_tr_rate = fly_rate.encode(X_tr_fly)
    rate_clf = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(alpha=2.0, max_iter=500))
    rate_clf.fit(Z_tr_rate, y_tr)

    fly_snn = FlyMushroomBody(input_dim=X_tr_fly.shape[1], n_kc=8000, k_in=24, sparsity=0.05, use_spiking=True, n_steps=20)
    Z_tr_snn = fly_snn.encode(X_tr_fly)
    snn_clf = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(alpha=2.0, max_iter=500))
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
    from sklearn.model_selection import train_test_split

    idx_tr, idx_val = train_test_split(
        np.arange(len(X_tr_fly)), test_size=0.2, stratify=y_tr, random_state=42
    )
    X_sub_tr, y_sub_tr = X_tr_fly[idx_tr], y_tr[idx_tr]
    X_sub_val, y_sub_val = X_tr_fly[idx_val], y_tr[idx_val]

    # Подбор разреженности k-WTA строго на Validation!
    sparsity_levels = [0.01, 0.03, 0.05, 0.10, 0.20]
    sparsity_val_accs: List[float] = []
    for sp in sparsity_levels:
        fb = FlyMushroomBody(input_dim=X_tr_fly.shape[1], n_kc=8000, k_in=24, sparsity=sp, use_spiking=False)
        clf = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(alpha=2.0, max_iter=500))
        clf.fit(fb.encode(X_sub_tr), y_sub_tr)
        acc = float(accuracy_score(y_sub_val, clf.predict(fb.encode(X_sub_val))))
        sparsity_val_accs.append(acc)
        print(f"  Sparsity={sp:.2f} -> Val Accuracy: {acc:.4f}")

    best_sp = sparsity_levels[int(np.argmax(sparsity_val_accs))]
    X_te_fly_clean = prep.transform_fly(X_te_imgs)
    best_fb = FlyMushroomBody(input_dim=X_tr_fly.shape[1], n_kc=8000, k_in=24, sparsity=best_sp, use_spiking=False)
    best_clf = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(alpha=2.0, max_iter=500))
    best_clf.fit(best_fb.encode(X_tr_fly), y_tr)
    best_test_acc = float(accuracy_score(y_te, best_clf.predict(best_fb.encode(X_te_fly_clean))))
    print(f"  Best sparsity по Val = {best_sp:.2f} -> однократная оценка на Test: {best_test_acc:.4f}")

    # Графики абляций
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, vals in curves.items():
        ax1.plot(noise_levels, vals, marker="o", linewidth=2, label=name)
    ax1.set_title("Устойчивость к гауссову шуму на знаках")
    ax1.set_xlabel("Noise std")
    ax1.set_ylabel("Test Accuracy")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot([s * 100 for s in sparsity_levels], sparsity_val_accs, marker="s", color="#55A868", linewidth=2, label="Validation")
    ax2.scatter([best_sp * 100], [best_test_acc], color="#C44E52", s=80, zorder=5, label=f"Best Test ({best_test_acc:.3f})")
    ax2.set_title("Подбор разреженности APL (k-WTA) на Validation")
    ax2.set_xlabel("Доля активных Kenyon Cells (%)")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(results_dir / "ablation_study.png", dpi=150)
    plt.close(fig)

    with open(results_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "noise_levels": noise_levels,
                "noise_curves": curves,
                "sparsity_levels": sparsity_levels,
                "sparsity_val_accuracy": sparsity_val_accs,
                "best_sparsity": best_sp,
                "best_test_accuracy": best_test_acc,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("Абляционные эксперименты сохранены в results/ablation_study.png и results/ablation.json")


if __name__ == "__main__":
    main()
