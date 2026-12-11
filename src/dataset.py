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


RTSD_CLASS_NAMES: Dict[str, str] = {
    "5_19_1": "5.19.1 / 5.16.1 Пешеходный переход",
    "5_19_2": "5.19.2 Пешеходный переход (лев.)",
    "2_1": "2.1 Главная дорога",
    "2_4": "2.4 Уступите дорогу",
    "2_5": "2.5 Движение без остановки запрещено (STOP)",
    "3_1": "3.1 Въезд запрещён (Кирпич)",
    "3_2": "3.2 Движение запрещено",
    "3_20": "3.20 Обгон запрещён",
    "3_24_n20": "3.24 Ограничение 20 км/ч",
    "3_24_n40": "3.24 Ограничение 40 км/ч",
    "3_24_n50": "3.24 Ограничение 50 км/ч",
    "3_24_n60": "3.24 Ограничение 60 км/ч",
    "3_27": "3.27 Остановка запрещена",
    "3_28": "3.28 Стоянка запрещена",
    "4_1_1": "4.1.1 Движение прямо",
    "4_1_4": "4.1.4 Движение прямо или направо",
    "4_2_1": "4.2.1 Объезд препятствия справа",
    "4_2_3": "4.2.3 Объезд препятствия справа или слева",
    "5_5": "5.5 Дорога с односторонним движением",
    "5_15_1": "5.15.1 Направления движения по полосам",
    "5_15_2": "5.15.2 Направление движения по полосе",
    "5_15_3": "5.15.3 Начало полосы",
    "5_15_5": "5.15.5 Конец полосы",
    "5_16": "5.16 Место остановки автобуса/троллейбуса",
    "5_20": "5.20 Искусственная неровность",
    "6_4": "6.4 Парковка (Место стоянки)",
    "6_16": "6.16 Стоп-линия",
    "1_17": "1.17 Искусственная неровность (предупр.)",
    "1_22": "1.22 Пешеходный переход (предупр.)",
    "1_23": "1.23 Дети",
    "1_25": "1.25 Дорожные работы",
    "7_3": "7.3 АЗС",
    "8_2_1": "8.2.1 Зона действия",
}


def load_rtsd_cis(
    parquet_path: str = "data/rtsd_cleaned.parquet",
    min_samples_per_class: int = 40,
    max_per_class: int = 350,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Image.Image], np.ndarray, List[Image.Image], np.ndarray, Dict[int, str]]:
    """Загружает датасет СНГ (RTSD / ГОСТ / СТБ РБ) из parquet без утечки треков (GroupShuffleSplit по sign_id)."""
    import io
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit

    df = pd.read_parquet(parquet_path)
    counts = df["sign_class"].value_counts()
    valid_classes = sorted(counts[counts >= min_samples_per_class].index.tolist())
    df = df[df["sign_class"].isin(valid_classes)].copy()

    # Балансировка: ограничиваем сверху max_per_class на класс (совместимо с pandas 3.x)
    df = (
        df.sample(frac=1.0, random_state=seed)
        .groupby("sign_class", sort=False)
        .head(max_per_class)
        .reset_index(drop=True)
    )

    class_to_id = {cls_name: i for i, cls_name in enumerate(valid_classes)}
    id_to_name = {
        i: RTSD_CLASS_NAMES.get(cls_name, f"СНГ {cls_name.replace('_', '.')}")
        for cls_name, i in class_to_id.items()
    }

    images: List[Image.Image] = []
    labels: List[int] = []
    groups: List[int] = []
    for _, row in df.iterrows():
        raw_bytes = row["image"]["bytes"]
        with Image.open(io.BytesIO(raw_bytes)) as im:
            images.append(im.convert("RGB"))
        labels.append(class_to_id[row["sign_class"]])
        groups.append(int(row["sign_id"]))

    y = np.array(labels, dtype=np.int64)
    g = np.array(groups, dtype=np.int64)
    idx = np.arange(len(images))
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(idx, y, groups=g))

    X_train = [images[i] for i in tr_idx]
    X_test = [images[i] for i in te_idx]
    return X_train, y[tr_idx], X_test, y[te_idx], id_to_name


def load_belgium_tsc(
    base_dir: str = "data/belgium_tsc",
    max_per_class: int = 350,
    seed: int = 42,
) -> Tuple[List[Image.Image], np.ndarray, List[Image.Image], np.ndarray, Dict[int, str]]:
    """Загружает европейский датасет BelgiumTSC (62 класса)."""
    rng = np.random.default_rng(seed)
    root = Path(base_dir)
    train_root = root / "Training"
    test_root = root / "Testing"

    class_dirs = sorted(d.name for d in train_root.iterdir() if d.is_dir())
    cls_to_id = {name: i for i, name in enumerate(class_dirs)}
    id_to_name = {i: f"EU-BE Class {name}" for name, i in cls_to_id.items()}

    def _read_split(split_root: Path):
        imgs: List[Image.Image] = []
        lbls: List[int] = []
        for cname in class_dirs:
            cdir = split_root / cname
            if not cdir.exists():
                continue
            files = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".ppm", ".png", ".jpg", ".jpeg"})
            if len(files) > max_per_class:
                chosen = rng.choice(len(files), size=max_per_class, replace=False)
                files = [files[i] for i in chosen]
            for p in files:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
                lbls.append(cls_to_id[cname])
        return imgs, np.array(lbls, dtype=np.int64)

    X_tr, y_tr = _read_split(train_root)
    X_te, y_te = _read_split(test_root)
    return X_tr, y_tr, X_te, y_te, id_to_name
