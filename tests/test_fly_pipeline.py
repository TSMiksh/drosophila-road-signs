import unittest
import numpy as np
from PIL import Image

from src.connectome_model import FlyConnectomeBrain
from src.fly_model import FlyMushroomBody, TorchLinearMBON
from src.preprocessing import OmmatidiaPreprocessor


class TestFlyPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.images = [
            Image.new("RGB", (40, 40), (200, 30, 30)),
            Image.new("RGB", (32, 48), (30, 60, 220)),
            Image.new("RGB", (50, 50), (240, 220, 40)),
        ]

    def test_preprocessor_shapes_and_range(self) -> None:
        prep = OmmatidiaPreprocessor(image_size=28)
        X_fly = prep.transform_fly(self.images)
        self.assertEqual(X_fly.shape, (3, 28 * 28 * 9))
        self.assertGreaterEqual(float(X_fly.min()), 0.0)
        self.assertLessEqual(float(X_fly.max()), 1.0001)

    def test_strict_kwta_sparsity(self) -> None:
        n_kc = 500
        sparsity = 0.05
        k_expected = int(n_kc * sparsity)
        fb = FlyMushroomBody(input_dim=100, n_kc=n_kc, k_in=10, sparsity=sparsity, use_spiking=False, seed=42)
        rng = np.random.default_rng(0)
        X = rng.random((10, 100), dtype=np.float32)
        Z = fb.encode(X)
        self.assertEqual(Z.shape, (10, n_kc))
        # Проверяем, что активных нейронов строго <= k_expected (без раздувания при ничьих)
        active_counts = np.count_nonzero(Z, axis=1)
        self.assertTrue(np.all(active_counts <= k_expected))
        self.assertTrue(np.all(active_counts > 0))

    def test_spiking_mode_reproducibility(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.random((8, 120), dtype=np.float32)
        fb1 = FlyMushroomBody(input_dim=120, n_kc=300, k_in=12, sparsity=0.05, use_spiking=True, n_steps=10, seed=7)
        fb2 = FlyMushroomBody(input_dim=120, n_kc=300, k_in=12, sparsity=0.05, use_spiking=True, n_steps=10, seed=7)
        np.testing.assert_allclose(fb1.encode(X), fb2.encode(X))

    def test_torch_linear_mbon_reproducible(self) -> None:
        rng = np.random.default_rng(2)
        X = rng.normal(size=(60, 50)).astype(np.float32)
        y = np.arange(60) % 3
        m1 = TorchLinearMBON(in_features=50, num_classes=3, epochs=5, seed=42).fit(X, y)
        m2 = TorchLinearMBON(in_features=50, num_classes=3, epochs=5, seed=42).fit(X, y)
        probs = m1.predict_proba(X[:5])
        np.testing.assert_allclose(probs, m2.predict_proba(X[:5]), atol=1e-5)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), atol=1e-5)

    def test_degree_preserving_rewiring(self) -> None:
        pre = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int64)
        post = np.array([1, 2, 2, 3, 3, 4, 0, 1], dtype=np.int64)
        post_new = FlyConnectomeBrain._degree_preserving_rewire(pre, post, n_swaps=20, seed=42)
        np.testing.assert_array_equal(np.bincount(post, minlength=5), np.bincount(post_new, minlength=5))


if __name__ == "__main__":
    unittest.main()
