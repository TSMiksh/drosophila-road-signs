from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.run_utils import make_logistic_regression


def evaluate_raw_linear_baseline(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    max_iter: int = 300,
) -> Dict[str, float]:
    """Линейный бейзлайн (LogisticRegression) напрямую по сырым пикселям."""
    clf = make_pipeline(
        StandardScaler(),
        make_logistic_regression(alpha=2.0, max_iter=max_iter),
    )
    clf.fit(X_train_raw, y_train)
    preds = clf.predict(X_test_raw)
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
    }


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def evaluate_cnn_baseline(
    X_train_cnn: np.ndarray,
    y_train: np.ndarray,
    X_test_cnn: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Небольшая CNN как ориентир потолка точности на тех же картинках 28x28."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = TensorDataset(
        torch.from_numpy(X_train_cnn), torch.from_numpy(y_train).long()
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test_cnn), torch.from_numpy(y_test).long()
    )
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    model = SimpleCNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            logits = model(xb.to(device))
            all_preds.append(logits.argmax(dim=1).cpu().numpy())

    preds = np.concatenate(all_preds)
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
    }
