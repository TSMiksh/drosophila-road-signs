from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from torchvision.datasets import GTSRB

# 43 класса GTSRB (Венская конвенция — совпадают по геометрии и пиктограммам со знаками РБ СТБ 1140-2013)
GTSRB_CLASS_NAMES: Dict[int, str] = {
    0: "20 km/h",
    1: "30 km/h",
    2: "50 km/h",
    3: "60 km/h",
    4: "70 km/h",
    5: "80 km/h",
    6: "End 80 km/h",
    7: "100 km/h",
    8: "120 km/h",
    9: "No passing",
    10: "No passing (>3.5t)",
    11: "Right-of-way next",
    12: "Priority road",
    13: "Yield (Уступи)",
    14: "Stop",
    15: "No vehicles",
    16: "No trucks (>3.5t)",
    17: "No entry (Кирпич)",
    18: "General caution",
    19: "Curve left",
    20: "Curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Ice/snow",
    31: "Wild animals",
    32: "End all limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Straight or right",
    37: "Straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout",
    41: "End no passing",
    42: "End no passing (>3.5t)",
}

# Подмножество из 10 характерных знаков для быстрого отладочного прогона
SUBSET_10_IDS = [1, 2, 12, 13, 14, 17, 18, 25, 33, 38]


def _extract_images_and_labels(
    dataset: GTSRB,
    allowed_classes: Optional[List[int]] = None,
    max_per_class: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Image.Image], np.ndarray]:
    rng = np.random.default_rng(seed)
    class_to_indices: Dict[int, List[int]] = {}

    # В torchvision GTSRB._samples хранит (path, label)
    for idx, (_, label) in enumerate(dataset._samples):
        if allowed_classes is not None and label not in allowed_classes:
            continue
        class_to_indices.setdefault(label, []).append(idx)

    selected_indices: List[int] = []
    for label, indices in sorted(class_to_indices.items()):
        if max_per_class is not None and len(indices) > max_per_class:
            chosen = rng.choice(indices, size=max_per_class, replace=False)
            selected_indices.extend(chosen.tolist())
        else:
            selected_indices.extend(indices)

    images: List[Image.Image] = []
    labels: List[int] = []
    for idx in selected_indices:
        img, label = dataset[idx]
        images.append(img.convert("RGB"))
        labels.append(label)

    return images, np.array(labels, dtype=np.int64)


def load_gtsrb(
    data_dir: str = "data",
    subset_10: bool = False,
    max_train_per_class: Optional[int] = None,
    max_test_per_class: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Image.Image], np.ndarray, List[Image.Image], np.ndarray, Dict[int, str]]:
    """
    Загружает датасет GTSRB (автоматически скачивает при отсутствии).
    При subset_10=True оставляет 10 базовых классов и перенумеровывает метки 0..9.
    """
    root = Path(data_dir)
    train_ds = GTSRB(root=str(root), split="train", download=True)
    test_ds = GTSRB(root=str(root), split="test", download=True)

    allowed = SUBSET_10_IDS if subset_10 else None
    X_train, y_train_raw = _extract_images_and_labels(
        train_ds, allowed_classes=allowed, max_per_class=max_train_per_class, seed=seed
    )
    X_test, y_test_raw = _extract_images_and_labels(
        test_ds, allowed_classes=allowed, max_per_class=max_test_per_class, seed=seed
    )

    if subset_10:
        id_map = {orig_id: new_id for new_id, orig_id in enumerate(SUBSET_10_IDS)}
        y_train = np.array([id_map[y] for y in y_train_raw], dtype=np.int64)
        y_test = np.array([id_map[y] for y in y_test_raw], dtype=np.int64)
        class_names = {new_id: GTSRB_CLASS_NAMES[orig_id] for orig_id, new_id in id_map.items()}
    else:
        y_train = y_train_raw
        y_test = y_test_raw
        class_names = GTSRB_CLASS_NAMES

    return X_train, y_train, X_test, y_test, class_names


def load_custom_rb_folder(
    custom_dir: str = "data/custom_rb",
) -> Tuple[List[Image.Image], List[str]]:
    """
    Загружает пользовательские фото белорусских дорожных знаков из структуры:
      data/custom_rb/<название_класса>/*.jpg|png|jpeg
    Возвращает список PIL-изображений и список строковых имён классов.
    """
    root = Path(custom_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Папка {root} не найдена. Создайте подпапки с названиями классов и положите туда фото."
        )

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images: List[Image.Image] = []
    labels: List[str] = []

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        class_name = class_dir.name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in exts:
                with Image.open(img_path) as im:
                    images.append(im.convert("RGB"))
                    labels.append(class_name)

    if not images:
        raise ValueError(f"В папке {root} не найдено изображений форматов {exts}.")

    return images, labels
