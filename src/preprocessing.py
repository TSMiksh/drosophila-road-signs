from typing import List

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


class OmmatidiaPreprocessor:
    """
    Предобработка изображений под фасеточное зрение дрозофилы:
    - Ресайз к разрешению омматидиев (по умолчанию 28x28 = 784 омматидия).
    - Сохранение 3 цветовых каналов (аналог фоторецепторов R7/R8).
    - Разделение локального контраста (Difference of Gaussians) на ON и OFF каналы
      (аналог нейронов ламины L1/L2).
    """

    def __init__(self, image_size: int = 28, sigma_center: float = 0.8, sigma_surround: float = 2.0):
        self.image_size = image_size
        self.sigma_center = sigma_center
        self.sigma_surround = sigma_surround

    def _resize_to_array(self, img: Image.Image) -> np.ndarray:
        resized = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        return arr  # (H, W, 3) in [0, 1]

    def _compute_on_off(self, rgb: np.ndarray) -> np.ndarray:
        # Яркость (аналог широкополосных фоторецепторов R1-R6)
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        center = gaussian_filter(lum, sigma=self.sigma_center)
        surround = gaussian_filter(lum, sigma=self.sigma_surround)
        dog = center - surround

        on_ch = np.maximum(0.0, dog)
        off_ch = np.maximum(0.0, -dog)

        # Нормировка к [0, 1] для стабильной работы синаптических весов / частоты спайков
        max_val = max(on_ch.max(), off_ch.max(), 1e-6)
        on_ch = on_ch / max_val
        off_ch = off_ch / max_val
        return np.stack([on_ch, off_ch], axis=-1)  # (H, W, 2)

    def transform_fly(self, images: List[Image.Image]) -> np.ndarray:
        """Возвращает вектор признаков [N, 5 * H * W]: RGB + ON/OFF каналы."""
        features = np.empty((len(images), self.image_size * self.image_size * 5), dtype=np.float32)
        for i, img in enumerate(images):
            rgb = self._resize_to_array(img)
            on_off = self._compute_on_off(rgb)
            combined = np.concatenate([rgb, on_off], axis=-1)  # (H, W, 5)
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
