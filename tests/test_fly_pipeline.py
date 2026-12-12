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

    def test_spiking_batch_invariance(self) -> None:
        X = np.random.default_rng(42).random((8, 120), dtype=np.float32)
        fb = FlyMushroomBody(input_dim=120, n_kc=300, k_in=12, use_spiking=True, n_steps=10)
        whole = fb.encode(X)
        np.testing.assert_array_equal(whole, np.vstack([fb.encode(row[None, :]) for row in X]))
        np.testing.assert_array_equal(whole[::-1], fb.encode(X[::-1]))
        np.testing.assert_array_equal(whole, fb._encode_spiking(fb._gain_control(X), batch_size=3))
        self.assertTrue(np.all(whole.sum(axis=1) <= int(fb.n_kc * fb.sparsity) + 1e-5))

    def test_group_split(self) -> None:
        from src.dataset import grouped_split_indices
        y = np.repeat([0, 1, 2], 12)
        groups = np.repeat(np.arange(12), 3)
        tr, te = grouped_split_indices(y, groups)
        self.assertFalse(set(groups[tr]) & set(groups[te]))
        self.assertEqual(set(y[tr]), set(y[te]))
        with self.assertRaises(ValueError):
            grouped_split_indices([0, 0, 1, 1], [1, 1, 2, 3])

    def test_degree_preserving_rewiring(self) -> None:
        pre = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int64)
        post = np.array([1, 2, 2, 3, 3, 4, 0, 1], dtype=np.int64)
        post_new = FlyConnectomeBrain._degree_preserving_rewire(pre, post, n_swaps=20, seed=42)
        np.testing.assert_array_equal(np.bincount(post, minlength=5), np.bincount(post_new, minlength=5))
        self.assertEqual(len(set(zip(pre, post_new))), len(pre))
        self.assertTrue(np.all(pre != post_new))

    def test_signed_rewiring(self) -> None:
        pre = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        post = np.array([1, 2, 2, 3, 3, 4, 4, 5, 5, 0, 0, 1])
        weights = np.tile([1.0, -1.0], 6)
        result = FlyConnectomeBrain._degree_preserving_rewire(pre, post, 200, 42, weights)
        for sign in (-1, 1):
            mask = np.sign(weights) == sign
            np.testing.assert_array_equal(np.bincount(post[mask], minlength=6), np.bincount(result[mask], minlength=6))
        self.assertEqual(len(set(zip(pre, result))), len(pre))
        self.assertTrue(np.all(pre != result))


if __name__ == "__main__":
    unittest.main()

    def test_safe_rb_split_small_classes(self) -> None:
        from finetune_rb import _safe_rb_split

        Z = np.zeros((3, 10), dtype=np.float32)
        y = np.array([0, 1, 2], dtype=np.int64)
        Z_tr, Z_val, y_tr, y_val = _safe_rb_split(Z, y)
        self.assertEqual(len(Z_tr), 3)
        self.assertEqual(len(Z_val), 3)

    def test_dashboard_status_payload(self) -> None:
        import dashboard

        payload = dashboard.build_status_payload()
        self.assertIn("active_metrics", payload)
        self.assertIn("training_status", payload)


    # --- extra tests ---
