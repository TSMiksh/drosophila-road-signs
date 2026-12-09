import json
import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import load_belgium_tsc, load_gtsrb, load_rtsd_cis
from src.fly_model import FlyMushroomBody
from src.preprocessing import OmmatidiaPreprocessor


class TorchLinearMBON:
    """Быстрый линейный декодер MBON на PyTorch (совместим с predict/predict_proba для 200+ классов)."""

    def __init__(self, in_features: int, num_classes: int, lr: float = 3e-3, epochs: int = 20):
        self.in_features = in_features
        self.num_classes = num_classes
        self.classes_ = np.arange(num_classes, dtype=np.int64)
        self.lr = lr
        self.epochs = epochs
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.linear = nn.Linear(in_features, num_classes)

    def fit(self, X: np.ndarray, y: np.ndarray, batch_size: int = 256) -> "TorchLinearMBON":
        self.mean_ = X.mean(axis=0, keepdims=True).astype(np.float32)
        self.std_ = (X.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
        X_norm = ((X - self.mean_) / self.std_).astype(np.float32)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.linear.to(device)
        ds = TensorDataset(torch.from_numpy(X_norm), torch.from_numpy(y).long())
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        opt = torch.optim.AdamW(self.linear.parameters(), lr=self.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.CrossEntropyLoss()

        self.linear.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(self.linear(xb), yb)
                loss.backward()
                opt.step()
            sched.step()

        self.linear.cpu().eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_norm = ((X - self.mean_) / self.std_).astype(np.float32)
        self.linear.eval()
        probs_list = []
        with torch.no_grad():
            for i in range(0, len(X_norm), 512):
                logits = self.linear(torch.from_numpy(X_norm[i : i + 512]))
                probs_list.append(torch.softmax(logits, dim=1).numpy())
        return np.vstack(probs_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def main() -> None:
    t0 = time.time()
    print("[1/4] Загрузка объединённой базы: СНГ (RTSD) + Европа (GTSRB + BelgiumTSC)...")
    X_tr_rtsd, y_tr_rtsd, X_te_rtsd, y_te_rtsd, names_rtsd = load_rtsd_cis(
        min_samples_per_class=40, max_per_class=300
    )
    X_tr_gtsrb, y_tr_gtsrb, X_te_gtsrb, y_te_gtsrb, names_gtsrb = load_gtsrb(
        max_train_per_class=300, max_test_per_class=100
    )
    X_tr_be, y_tr_be, X_te_be, y_te_be, names_be = load_belgium_tsc(max_per_class=250)

    # Объединяем пространства меток: RTSD -> GTSRB -> BelgiumTSC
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
    y_train = np.concatenate([y_tr_rtsd, y_tr_gtsrb + offset_gtsrb, y_tr_be + offset_be])

    X_test_imgs = X_te_rtsd + X_te_gtsrb + X_te_be
    y_test = np.concatenate([y_te_rtsd, y_te_gtsrb + offset_gtsrb, y_te_be + offset_be])

    print(
        f"  Итого: {len(class_names)} классов (СНГ: {len(names_rtsd)}, DE: {len(names_gtsrb)}, BE: {len(names_be)}) | "
        f"Train: {len(X_train_imgs)}, Test: {len(X_test_imgs)} ({time.time() - t0:.1f}s)"
    )

    print("[2/4] Предобработка под фасеточное зрение (28x28, RGB + ON/OFF + Lobula)...")
    prep = OmmatidiaPreprocessor(image_size=28)
    X_tr_fly = prep.transform_fly(X_train_imgs)
    X_te_fly = prep.transform_fly(X_test_imgs)

    print("[3/4] Кодирование мозгом мухи (FlyMushroomBody: n_kc=8000, Spiking LIF)...")
    fly_brain = FlyMushroomBody(
        input_dim=X_tr_fly.shape[1],
        n_kc=8000,
        k_in=24,
        sparsity=0.05,
        use_spiking=True,
        n_steps=20,
    )
    Z_tr = fly_brain.encode(X_tr_fly)
    Z_te = fly_brain.encode(X_te_fly)

    print("[4/4] Обучение MBON-декодера на всех классах Европы и СНГ...")
    mbon = TorchLinearMBON(in_features=Z_tr.shape[1], num_classes=len(class_names), epochs=20)
    mbon.fit(Z_tr, y_train)

    preds = mbon.predict(Z_te)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))
    acc_cis = float(accuracy_score(y_te_rtsd, mbon.predict(Z_te[: len(y_te_rtsd)])))

    print(f"  -> Общая Accuracy ({len(class_names)} классов): {acc:.4f} | Macro F1: {f1:.4f}")
    print(f"  -> Отдельно на знаках СНГ/РБ (RTSD): {acc_cis:.4f}")

    # Сохраняем бандл для дашборда и инференса
    Path("models").mkdir(exist_ok=True)
    joblib.dump(
        {
            "preprocessor": prep,
            "fly_brain": fly_brain,
            "mbon_clf": mbon,
            "class_names": class_names,
        },
        "models/fly_brain_bundle.joblib",
    )

    metrics_path = Path("results/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics[f"Fly Brain Spiking ({len(class_names)} EU+CIS)"] = {
        "accuracy": acc,
        "macro_f1": f1,
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Готово! Обновлённая модель (Европа + СНГ) сохранена в models/fly_brain_bundle.joblib")


if __name__ == "__main__":
    main()
