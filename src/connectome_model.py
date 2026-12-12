from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from src.fly_model import BaseFlyBrain


class FlyConnectomeBrain(BaseFlyBrain):
    """
    Резервуар на базе РЕАЛЬНОГО коннектома мозга взрослой дрозофилы (FlyWire v783, Shiu et al. 2024):
      - Загружает реальные возбуждающие и тормозные синапсы из Connectivity_783.parquet.
      - Выделяет ядро из n_neurons наиболее связанных нейронов (сохраняя реальную топологию и знаки синапсов).
      - Подаёт зрительные признаки на нейроны с высоким исходящим трафиком (проекционные входы).
      - Симулирует спайковую динамику LIF и снимает частоты спайков (firing rates) со всего ядра.
    """

    def __init__(
        self,
        input_dim: int,
        parquet_path: str = "external/Drosophila_brain_model/Connectivity_783.parquet",
        n_neurons: int = 12000,
        n_input_neurons: int = 1000,
        k_in: int = 24,
        n_steps: int = 15,
        lif_decay: float = 0.85,
        v_th: float = 1.0,
        syn_scale: float = 0.03,
        shuffle_edges: bool = False,
        no_recurrence: bool = False,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.parquet_path = parquet_path
        self.n_neurons = n_neurons
        self.n_input_neurons = n_input_neurons
        self.k_in = k_in
        self.n_steps = n_steps
        self.lif_decay = lif_decay
        self.v_th = v_th
        self.syn_scale = syn_scale
        self.shuffle_edges = shuffle_edges
        self.no_recurrence = no_recurrence
        self.seed = seed

        (self.W_conn, self.input_indices, self.n_connections, self.n_exc, self.n_inh,
         self.rewired_fraction, self.absolute_connectivity_weight) = self._load_connectome(
            parquet_path, n_neurons, n_input_neurons, syn_scale, shuffle_edges, seed
        )
        if no_recurrence:
            self.W_conn = sparse.csr_matrix((n_neurons, n_neurons), dtype=np.float32)
            self.n_connections = 0
            self.n_exc = 0
            self.n_inh = 0
            self.rewired_fraction = 0.0
            self.absolute_connectivity_weight = 0.0
        self.n_synapses = self.n_connections  # legacy name; counts neuron-pair edges, not contacts
        self.W_in = self._build_input_projection(input_dim, n_input_neurons, k_in, seed)

    @staticmethod
    def _degree_preserving_rewire(
        pre: np.ndarray, post: np.ndarray, n_swaps: int, seed: int,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Swap targets of same-sign edges; preserve signed degrees of a simple graph.

        Existing self-loops are retained, but no new self-loops or parallel
        edges are introduced. Outgoing edge weights stay with their source.
        n_swaps counts attempts, not accepted swaps.
        """
        rng = np.random.default_rng(seed)
        post_new = post.copy()
        m = len(post_new)
        if m < 2:
            return post_new
        signs = np.ones(m, dtype=np.int8) if weights is None else np.sign(weights)
        stride = max(int(pre.max()), int(post.max())) + 1
        edges = {int(a) * stride + int(b) for a, b in zip(pre, post)}
        if len(edges) != m:
            raise ValueError("Rewiring expects unique ordered neuron pairs; aggregate duplicates first")
        pools = [np.flatnonzero(signs == sign) for sign in (-1, 0, 1)]
        for pool in pools:
            if len(pool) < 2:
                continue
            attempts = int(round(n_swaps * len(pool) / m))
            for a, b in zip(rng.choice(pool, size=attempts), rng.choice(pool, size=attempts)):
                u, v = int(pre[a]), int(post_new[a])
                x, y = int(pre[b]), int(post_new[b])
                if u == x or v == y or u == v or x == y or u == y or x == v:
                    continue
                new_a, new_b = u * stride + y, x * stride + v
                if new_a in edges or new_b in edges:
                    continue
                edges.remove(u * stride + v)
                edges.remove(x * stride + y)
                edges.add(new_a)
                edges.add(new_b)
                post_new[a], post_new[b] = y, v
        return post_new

    @staticmethod
    def _load_connectome(
        parquet_path: str,
        n_neurons: int,
        n_input_neurons: int,
        syn_scale: float,
        shuffle_edges: bool,
        seed: int,
    ) -> Tuple[sparse.csr_matrix, np.ndarray, int, int, int, float, float]:
        path = Path(parquet_path)
        if not path.exists():
            raise FileNotFoundError(f"Коннектом не найден: {path}")

        df = pd.read_parquet(
            path,
            columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"],
        )

        # Оцениваем суммарную степень (число синапсов) каждого нейрона
        pre = df["Presynaptic_Index"].to_numpy(dtype=np.int64)
        post = df["Postsynaptic_Index"].to_numpy(dtype=np.int64)
        weights = df["Excitatory x Connectivity"].to_numpy(dtype=np.float32)

        max_idx = max(int(pre.max()), int(post.max())) + 1
        degree = np.bincount(pre, minlength=max_idx) + np.bincount(post, minlength=max_idx)

        # Выбираем топ n_neurons самых связанных нейронов ядра мозга
        core_ids = np.argsort(degree)[::-1][:n_neurons]
        remap = np.full(max_idx, -1, dtype=np.int64)
        remap[core_ids] = np.arange(n_neurons, dtype=np.int64)

        pre_mapped = remap[pre]
        post_mapped = remap[post]
        mask = (pre_mapped >= 0) & (post_mapped >= 0)

        pre_sub = pre_mapped[mask]
        post_sub = post_mapped[mask]
        if not np.isfinite(weights).all():
            raise ValueError("Connectome contains non-finite weights")
        # Work with unique ordered pairs before rewiring and counting degrees.
        unscaled = sparse.coo_matrix((weights[mask], (pre_sub, post_sub)), shape=(n_neurons, n_neurons)).tocsr()
        unscaled.eliminate_zeros()
        pairs = unscaled.tocoo()
        pre_sub, post_sub = pairs.row, pairs.col
        absolute_connectivity_weight = float(np.abs(pairs.data).sum(dtype=np.float64))
        w_sub = pairs.data * syn_scale
        rewired_fraction = 0.0

        n_exc = int(np.sum(w_sub > 0))
        n_inh = int(np.sum(w_sub < 0))

        if shuffle_edges:
            original_post = post_sub.copy()
            post_sub = FlyConnectomeBrain._degree_preserving_rewire(
                pre_sub, post_sub, n_swaps=5 * len(post_sub), seed=seed, weights=w_sub
            )
            rewired_fraction = float(np.mean(post_sub != original_post)) if len(post_sub) else 0.0

        W_conn = sparse.coo_matrix((w_sub, (pre_sub, post_sub)), shape=(n_neurons, n_neurons)).tocsr()

        # Входные нейроны — первые n_input_neurons с самым высоким исходящим трафиком в ядре
        out_deg = np.bincount(pre_sub, minlength=n_neurons)
        input_indices = np.argsort(out_deg)[::-1][:n_input_neurons]
        return W_conn, input_indices, int(len(w_sub)), n_exc, n_inh, rewired_fraction, absolute_connectivity_weight

    @staticmethod
    def _build_input_projection(
        input_dim: int, n_input_neurons: int, k_in: int, seed: int
    ) -> sparse.csr_matrix:
        rng = np.random.default_rng(seed + 10)
        rows = np.repeat(np.arange(n_input_neurons), k_in)
        cols = np.empty(n_input_neurons * k_in, dtype=np.int64)
        for j in range(n_input_neurons):
            cols[j * k_in : (j + 1) * k_in] = rng.choice(input_dim, size=k_in, replace=False)
        data = rng.uniform(0.4, 1.2, size=n_input_neurons * k_in).astype(np.float32)
        return sparse.coo_matrix((data, (cols, rows)), shape=(input_dim, n_input_neurons)).tocsr()

    def encode(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
        X_norm = (X / norms).astype(np.float32)

        n_samples = X_norm.shape[0]
        rates_out = np.zeros((n_samples, self.n_neurons), dtype=np.float32)

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            bs = end - start

            # Входной ток на выбранные сенсорные/проекционные нейроны коннектома
            in_drive = (X_norm[start:end] @ self.W_in).astype(np.float32)  # [B, n_input_neurons]
            # Масштабируем входной ток так, чтобы он вызывал стабильные спайки
            in_drive = in_drive / (np.max(in_drive, axis=1, keepdims=True) + 1e-6) * 0.9

            v = np.zeros((bs, self.n_neurons), dtype=np.float32)
            spikes = np.zeros((bs, self.n_neurons), dtype=np.float32)
            spike_counts = np.zeros((bs, self.n_neurons), dtype=np.float32)

            for _ in range(self.n_steps):
                rec_current = spikes @ self.W_conn
                v = self.lif_decay * v + rec_current
                v[:, self.input_indices] += in_drive

                fired = v > self.v_th
                spikes = fired.astype(np.float32)
                spike_counts += spikes
                v = np.where(fired, 0.0, v)

            rates_out[start:end] = spike_counts / float(self.n_steps)

        return rates_out
