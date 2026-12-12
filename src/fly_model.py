from abc import ABC, abstractmethod
import hashlib
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from scipy import sparse


class BaseFlyBrain(ABC):
    """Единый интерфейс для любой модели мозга мухи (Mushroom Body, SNN, FlyWire Connectome)."""

    @abstractmethod
    def encode(self, X: np.ndarray) -> np.ndarray:
        """Преобразует входные признаки [N, D_in] в спайковые/нейронные активации [N, D_brain]."""
        raise NotImplementedError

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "BaseFlyBrain":
        return joblib.load(path)


class FlyMushroomBody(BaseFlyBrain):
    """
    Биоинспирированная модель зрительной проекции и грибовидных тел дрозофилы:
      1. Gain control (нормализация входа, как в антеннальной/оптической доле).
      2. Разреженная случайная проекция PN -> Kenyon Cells (KC):
         каждая клетка Кеньона получает входы от k_in случайных рецепторов.
      3. Латеральное торможение через нейрон APL (k-WTA):
         активными остаются только топ-sparsity нейронов KC.
      4. Опциональный спайковый режим (use_spiking=True): LIF-нейроны с пуассоновскими спайками.
    """

    def __init__(
        self,
        input_dim: int,
        n_kc: int = 8000,
        k_in: int = 24,
        sparsity: float = 0.05,
        use_spiking: bool = False,
        n_steps: int = 25,
        lif_decay: float = 0.85,
        seed: int = 42,
    ):
        if not (0 < k_in <= input_dim and n_kc > 0 and n_steps > 0 and 0 < sparsity <= 1 and 0 <= lif_decay <= 1):
            raise ValueError("Invalid Mushroom Body hyperparameters")
        self.input_dim = input_dim
        self.n_kc = n_kc
        self.k_in = k_in
        self.sparsity = sparsity
        self.use_spiking = use_spiking
        self.n_steps = n_steps
        self.lif_decay = lif_decay
        self.seed = seed

        self.W_kc = self._build_sparse_wiring(input_dim, n_kc, k_in, seed)

    @staticmethod
    def _build_sparse_wiring(
        input_dim: int, n_kc: int, k_in: int, seed: int
    ) -> sparse.csr_matrix:
        rng = np.random.default_rng(seed)
        rows = np.repeat(np.arange(n_kc), k_in)
        cols = np.empty(n_kc * k_in, dtype=np.int64)
        for j in range(n_kc):
            cols[j * k_in : (j + 1) * k_in] = rng.choice(input_dim, size=k_in, replace=False)

        # Положительные синаптические веса (возбуждающие связи PN -> KC)
        data = rng.uniform(0.5, 1.5, size=n_kc * k_in).astype(np.float32)
        # Матрица формы [input_dim, n_kc] для быстрого X @ W
        W = sparse.coo_matrix((data, (cols, rows)), shape=(input_dim, n_kc)).tocsr()
        return W

    @staticmethod
    def _gain_control(X: np.ndarray) -> np.ndarray:
        """L2-нормализация по каждому стимулу (устойчивость к яркости без потери знака)."""
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        return (X / norms).astype(np.float32)

    def _apply_apl_kwta(self, H: np.ndarray) -> np.ndarray:
        """Глобальное торможение APL: оставляет строго top-k самых активных KC на каждый стимул."""
        k = max(1, int(self.n_kc * self.sparsity))
        if k >= self.n_kc:
            return np.maximum(0.0, H).astype(np.float32)

        top_idx = np.argpartition(H, -k, axis=1)[:, -k:]
        Z = np.zeros_like(H, dtype=np.float32)
        rows = np.arange(H.shape[0])[:, None]
        vals = np.maximum(0.0, H[rows, top_idx])
        Z[rows, top_idx] = vals
        return Z

    def _encode_rate(self, X_norm: np.ndarray) -> np.ndarray:
        H = X_norm @ self.W_kc  # [N, n_kc]
        return self._apply_apl_kwta(H)

    def _encode_spiking(self, X_norm: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Симуляция LIF-нейронов KC с пуассоновским кодированием входа и строгим k-WTA APL."""
        n_samples = X_norm.shape[0]
        rates_out = np.zeros((n_samples, self.n_kc), dtype=np.float32)

        max_x = np.max(X_norm, axis=1, keepdims=True) + 1e-6
        probs = 0.5 * (X_norm / max_x)

        k_active = max(1, int(self.n_kc * self.sparsity))

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            bs = end - start
            p_batch = probs[start:end]
            # Each stimulus gets a stable independent pseudo-random stream.
            # Encoding no longer depends on position or batch size.
            streams = [
                np.random.default_rng(np.random.SeedSequence([
                    self.seed + 1, *np.frombuffer(
                        hashlib.blake2b(row.astype("<f4", copy=False).tobytes(), digest_size=16).digest(),
                        dtype="<u4"
                    ).tolist()
                ]))
                for row in p_batch
            ]
            v = np.zeros((bs, self.n_kc), dtype=np.float32)
            spike_counts = np.zeros((bs, self.n_kc), dtype=np.float32)
            row_idx = np.arange(bs)[:, None]

            for _ in range(self.n_steps):
                uniforms = np.stack([stream.random(self.input_dim, dtype=np.float32) for stream in streams])
                in_spikes = (uniforms < p_batch).astype(np.float32)
                current = in_spikes @ self.W_kc
                v = self.lif_decay * v + current

                top_idx = np.argpartition(v, -k_active, axis=1)[:, -k_active:]
                fired = np.zeros((bs, self.n_kc), dtype=bool)
                fired[row_idx, top_idx] = v[row_idx, top_idx] > 0.5
                spike_counts += fired.astype(np.float32)
                v = np.where(fired, 0.0, v)

            rates_out[start:end] = spike_counts / float(self.n_steps)

        return rates_out

    def encode(self, X: np.ndarray) -> np.ndarray:
        X_norm = self._gain_control(X)
        if self.use_spiking:
            return self._encode_spiking(X_norm)
        return self._encode_rate(X_norm)


class TorchLinearMBON:
    """Линейный декодер MBON на PyTorch с воспроизводимым seed и валидацией."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        lr: float = 3e-3,
        epochs: int = 25,
        seed: int = 42,
        early_stopping_metric: str = "val_acc",
    ):
        import torch
        import torch.nn as nn

        if early_stopping_metric not in ("val_acc", "val_macro_f1"):
            raise ValueError(f"Unsupported early_stopping_metric: {early_stopping_metric}")

        torch.manual_seed(seed)
        self.in_features = in_features
        self.num_classes = num_classes
        self.classes_ = np.arange(num_classes, dtype=np.int64)
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.early_stopping_metric = early_stopping_metric
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.linear = nn.Linear(in_features, num_classes)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        batch_size: int = 256,
        on_epoch=None,
    ) -> "TorchLinearMBON":
        import copy
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.mean_ = X.mean(axis=0, keepdims=True).astype(np.float32)
        self.std_ = (X.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
        X_norm = ((X - self.mean_) / self.std_).astype(np.float32)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.linear.to(device)
        ds = TensorDataset(torch.from_numpy(X_norm), torch.from_numpy(y).long())
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

        opt = torch.optim.AdamW(self.linear.parameters(), lr=self.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.CrossEntropyLoss()

        best_val_acc = -1.0
        best_state = None
        patience_left = 5

        if X_val is not None and y_val is not None:
            X_val_norm = ((X_val - self.mean_) / self.std_).astype(np.float32)
            X_val_t = torch.from_numpy(X_val_norm).to(device)

        for epoch in range(1, self.epochs + 1):
            self.linear.train()
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(self.linear(xb), yb)
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * len(xb)
            sched.step()
            avg_loss = total_loss / max(1, len(X_norm))

            val_score = None
            if X_val is not None and y_val is not None:
                self.linear.eval()
                with torch.no_grad():
                    val_preds = self.linear(X_val_t).argmax(dim=1).cpu().numpy()
                if self.early_stopping_metric == "val_macro_f1":
                    from sklearn.metrics import f1_score

                    val_score = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
                else:
                    val_score = float(np.mean(val_preds == y_val))
                if val_score > best_val_acc:
                    best_val_acc = val_score
                    best_state = copy.deepcopy(self.linear.state_dict())
                    patience_left = 5
                else:
                    patience_left -= 1

            if on_epoch is not None:
                on_epoch(epoch, self.epochs, avg_loss, val_score)

            if X_val is not None and patience_left <= 0:
                break

        if best_state is not None:
            self.linear.load_state_dict(best_state)
        self.linear.cpu().eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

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
