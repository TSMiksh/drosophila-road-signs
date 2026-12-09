from abc import ABC, abstractmethod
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
        n_kc: int = 4000,
        k_in: int = 16,
        sparsity: float = 0.05,
        use_spiking: bool = False,
        n_steps: int = 25,
        lif_decay: float = 0.85,
        seed: int = 42,
    ):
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
        """Центрирование и L2-нормализация по каждому стимулу (устойчивость к перепадам освещения)."""
        X_centered = X - X.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(X_centered, axis=1, keepdims=True) + 1e-6
        X_norm = X_centered / norms
        # Сдвигаем в неотрицательную область, чтобы сохранить смысл частоты спайков
        return np.maximum(0.0, X_norm)

    def _apply_apl_kwta(self, H: np.ndarray) -> np.ndarray:
        """Глобальное торможение APL: оставляет только top-k самых активных KC на каждый стимул."""
        k = max(1, int(self.n_kc * self.sparsity))
        if k >= self.n_kc:
            return np.maximum(0.0, H)

        # Находим порог k-го максимума в каждой строке за O(N * n_kc)
        thresh_idx = self.n_kc - k
        thresholds = np.partition(H, thresh_idx, axis=1)[:, thresh_idx : thresh_idx + 1]
        Z = np.where((H >= thresholds) & (H > 0), H, 0.0).astype(np.float32)
        return Z

    def _encode_rate(self, X_norm: np.ndarray) -> np.ndarray:
        H = X_norm @ self.W_kc  # [N, n_kc]
        return self._apply_apl_kwta(H)

    def _encode_spiking(self, X_norm: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Симуляция LIF-нейронов KC с пуассоновским кодированием входа и торможением APL."""
        rng = np.random.default_rng(self.seed + 1)
        n_samples = X_norm.shape[0]
        rates_out = np.zeros((n_samples, self.n_kc), dtype=np.float32)

        # Масштабируем входные вероятности спайков в разумный диапазон [0, 0.6]
        max_x = np.max(X_norm, axis=1, keepdims=True) + 1e-6
        probs = 0.5 * (X_norm / max_x)

        k_active = max(1, int(self.n_kc * self.sparsity))
        thresh_idx = self.n_kc - k_active

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            p_batch = probs[start:end]  # [B, D_in]
            v = np.zeros((end - start, self.n_kc), dtype=np.float32)
            spike_counts = np.zeros((end - start, self.n_kc), dtype=np.float32)

            for _ in range(self.n_steps):
                in_spikes = (rng.random(p_batch.shape) < p_batch).astype(np.float32)
                current = in_spikes @ self.W_kc
                v = self.lif_decay * v + current

                # APL-торможение: на каждом шаге спайкуют только топ-k нейронов с самым высоким потенциалом
                step_thresh = np.partition(v, thresh_idx, axis=1)[:, thresh_idx : thresh_idx + 1]
                fired = (v >= step_thresh) & (v > 0.5)
                spike_counts += fired.astype(np.float32)
                # Сброс потенциала после спайка
                v = np.where(fired, 0.0, v)

            rates_out[start:end] = spike_counts / float(self.n_steps)

        return rates_out

    def encode(self, X: np.ndarray) -> np.ndarray:
        X_norm = self._gain_control(X)
        if self.use_spiking:
            return self._encode_spiking(X_norm)
        return self._encode_rate(X_norm)
