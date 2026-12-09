from typing import List

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter


_EDGE_KERNELS = [
    np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),   # 0° (вертикальные края)
    np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),   # 90° (горизонтальные края)
    np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32),   # 45°
    np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32),   # 135°
]


class OmmatidiaPreprocessor:
    """
    Предобработка изображений под фасеточное зрение дрозофилы:
    - Ресайз к разрешению омматидиев (по умолчанию 28x28 = 784 омматидия).
    - Сохранение 3 цветовых каналов (аналог фоторецепторов R7/R8).
    - Разделение локального контраста (Difference of Gaussians) на ON и OFF каналы
      (аналог нейронов ламины L1/L2).
    - 4 канала ориентированных границ (аналог нейронов медуллы/лобулы).
    """

    def __init__(self, image_size: int = 28, sigma_center: float = 0.8, sigma_surround: float = 2.0):
        self.image_size = image_size
        self.sigma_center = sigma_center
        self.sigma_surround = sigma_surround

    def _resize_to_array(self, img: Image.Image) -> np.ndarray:
        resized = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        return arr  # (H, W, 3) in [0, 1]

    def _compute_optic_lobe(self, rgb: np.ndarray) -> np.ndarray:
        # Яркость (аналог широкополосных фоторецепторов R1-R6)
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        center = gaussian_filter(lum, sigma=self.sigma_center)
        surround = gaussian_filter(lum, sigma=self.sigma_surround)
        dog = center - surround

        on_ch = np.maximum(0.0, dog)
        off_ch = np.maximum(0.0, -dog)
        max_val = max(on_ch.max(), off_ch.max(), 1e-6)
        on_ch = on_ch / max_val
        off_ch = off_ch / max_val

        # Ориентированные границы (Lobula / Medulla)
        edges = []
        for k in _EDGE_KERNELS:
            resp = np.abs(convolve(lum, k, mode="nearest"))
            resp = resp / max(resp.max(), 1e-6)
            edges.append(resp)

        return np.stack([on_ch, off_ch, *edges], axis=-1)  # (H, W, 6)

    def transform_fly(self, images: List[Image.Image]) -> np.ndarray:
        """Возвращает вектор признаков [N, 9 * H * W]: RGB + ON/OFF + 4 ориентации границ."""
        features = np.empty((len(images), self.image_size * self.image_size * 9), dtype=np.float32)
        for i, img in enumerate(images):
            rgb = self._resize_to_array(img)
            optic = self._compute_optic_lobe(rgb)
            combined = np.concatenate([rgb, optic], axis=-1)  # (H, W, 9)
            features[i] = combined.reshape(-1)
        return features

    def transform_raw(self, images: List[Image.Image]) -> np.ndarray:
        """Возвращает сырые RGB-пиксели [N, 3 * H * W] для бейзлайна."""
        features = np.empty((len(images), self.image_size * self.image_size * 3), dtype=np.float32)
        for i, img in enumerate(images):
            rgb = self._resize_to_array(img)
            features[i] = rgb.reshape(-1)
        return features

    def transform_cnn(self, images: List[Image.Image]) -> np.ndarray:
        """Возвращает тензор [N, 3, H, W] для свёрточного бейзлайна."""
        tensors = np.empty((len(images), 3, self.image_size, self.image_size), dtype=np.float32)
        for i, img in enumerate(images):
            rgb = self._resize_to_array(img)
            tensors[i] = np.transpose(rgb, (2, 0, 1))
        return tensors
