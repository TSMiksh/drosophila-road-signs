import argparse
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import load_belgium_tsc, load_custom_rb_folder, load_gtsrb, load_rtsd_cis
from src.fly_model import TorchLinearMBON
from src.run_utils import make_logistic_regression


def _safe_rb_split(Z: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 42):
    counts = np.bincount(y)
    min_count = int(counts[counts > 0].min()) if len(counts) else 0
    if len(Z) < 4 or min_count < 2:
        return Z, Z, y, y
    n_classes = int((counts > 0).sum())
    if int(len(Z) * test_size) < n_classes:
        return train_test_split(Z, y, test_size=test_size, random_state=seed)
    return train_test_split(Z, y, test_size=test_size, stratify=y, random_state=seed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Дообучение модели мозга мухи на новых фотографиях знаков РБ"
    )
    parser.add_argument("--bundle", type=str, default="models/fly_brain_bundle.joblib")
    parser.add_argument("--custom-dir", type=str, default="data/custom_rb")
    parser.add_argument(
        "--mode",
        choices=["merge-base", "merge-gtsrb", "rb-only"],
        default="merge-base",
        help="merge-base: объединить со всеми базовыми классами бандла и переобучить MBON; rb-only: только знаки РБ",
    )
    parser.add_argument("--subset-10", action="store_true", help="Если базовый бандл обучен на 10 классах GTSRB")
    parser.add_argument("--out-bundle", type=str, default="models/fly_brain_rb_bundle.joblib")
    args = parser.parse_args()

    bundle = joblib.load(args.bundle)
    prep = bundle["preprocessor"]
    fly_brain = bundle["fly_brain"]
    base_class_names: Dict[int, str] = bundle["class_names"]
    offsets: Dict[str, int] = dict(bundle.get("offsets", {}))
    config = bundle.get("config", {})
    if args.mode == "merge-gtsrb" and "rtsd" in offsets:
        parser.error("merge-gtsrb cannot preserve a multi-dataset bundle; use merge-base or a GTSRB-only bundle")
    if args.mode != "rb-only" and config.get("script") == "finetune_rb":
        parser.error("Use the original base bundle and all custom photos for repeated retraining")
    subset_10 = config.get("args", config).get("subset_10", args.subset_10)
    seed = int(config.get("seed", 42))

    def check_mapping(names, offset=0, prefix=""):
        expected = {offset + k: prefix + v for k, v in names.items()}
        if any(base_class_names.get(k) != v for k, v in expected.items()):
            raise ValueError("Base dataset class mapping changed; retrain the base bundle")

    print(f"Загрузка белорусских знаков из {args.custom_dir}...")
    rb_imgs, rb_str_labels = load_custom_rb_folder(args.custom_dir)
    Z_rb = fly_brain.encode(prep.transform_fly(rb_imgs))

    if args.mode == "rb-only":
        offsets = {}
        unique_names = sorted(set(rb_str_labels))
        name_to_id = {name: i for i, name in enumerate(unique_names)}
        y_rb = np.array([name_to_id[s] for s in rb_str_labels], dtype=np.int64)
        new_class_names = {i: name for name, i in name_to_id.items()}

        Z_tr, Z_val, y_tr, y_val = _safe_rb_split(Z_rb, y_rb, test_size=0.25, seed=42)
        mbon = make_pipeline(
            StandardScaler(with_mean=False),
            make_logistic_regression(alpha=2.0, max_iter=500),
        )
        mbon.fit(Z_tr, y_tr)
        preds = mbon.predict(Z_val)
        print(f"Validation Accuracy (RB-only): {accuracy_score(y_val, preds):.4f}")
        print(classification_report(y_val, preds, target_names=unique_names, zero_division=0))
    else:
        print("Загрузка базовых датасетов согласно сохранённым смещениям (offsets)...")
        Z_tr_parts: List[np.ndarray] = []
        y_tr_parts: List[np.ndarray] = []
        Z_te_parts: List[np.ndarray] = []
        y_te_parts: List[np.ndarray] = []

        if "rtsd" in offsets:
            X_tr_r, y_tr_r, X_te_r, y_te_r, names_r = load_rtsd_cis(min_samples_per_class=40, max_per_class=300, seed=seed)
            check_mapping(names_r, offsets["rtsd"])
            if len(names_r) != offsets.get("rtsd_count"):
                raise ValueError("RTSD class count changed")
            Z_tr_parts.append(fly_brain.encode(prep.transform_fly(X_tr_r)))
            y_tr_parts.append(y_tr_r + offsets["rtsd"])
            Z_te_parts.append(fly_brain.encode(prep.transform_fly(X_te_r)))
            y_te_parts.append(y_te_r + offsets["rtsd"])

            X_tr_g, y_tr_g, X_te_g, y_te_g, names_g = load_gtsrb(max_train_per_class=300, max_test_per_class=100, seed=seed)
            check_mapping(names_g, offsets["gtsrb"], "EU-DE ")
            if len(names_g) != offsets.get("gtsrb_count"):
                raise ValueError("GTSRB class count changed")
            Z_tr_parts.append(fly_brain.encode(prep.transform_fly(X_tr_g)))
            y_tr_parts.append(y_tr_g + offsets["gtsrb"])
            Z_te_parts.append(fly_brain.encode(prep.transform_fly(X_te_g)))
            y_te_parts.append(y_te_g + offsets["gtsrb"])

            X_tr_b, y_tr_b, X_te_b, y_te_b, names_b = load_belgium_tsc(max_per_class=250, seed=seed)
            check_mapping(names_b, offsets["belgium"])
            if len(names_b) != offsets.get("belgium_count"):
                raise ValueError("BelgiumTSC class count changed")
            Z_tr_parts.append(fly_brain.encode(prep.transform_fly(X_tr_b)))
            y_tr_parts.append(y_tr_b + offsets["belgium"])
            Z_te_parts.append(fly_brain.encode(prep.transform_fly(X_te_b)))
            y_te_parts.append(y_te_b + offsets["belgium"])
        else:
            X_tr_g, y_tr_g, X_te_g, y_te_g, names_g = load_gtsrb(subset_10=subset_10, seed=seed)
            check_mapping(names_g)
            if base_class_names != names_g:
                raise ValueError("Bundle is not a matching GTSRB base; select the original base bundle")
            Z_tr_parts.append(fly_brain.encode(prep.transform_fly(X_tr_g)))
            y_tr_parts.append(y_tr_g)
            Z_te_parts.append(fly_brain.encode(prep.transform_fly(X_te_g)))
            y_te_parts.append(y_te_g)

        Z_tr_base = np.vstack(Z_tr_parts)
        y_tr_base = np.concatenate(y_tr_parts)
        Z_te_base = np.vstack(Z_te_parts)
        y_te_base = np.concatenate(y_te_parts)

        name_to_id = {name: idx for idx, name in base_class_names.items()}
        next_id = max(base_class_names.keys()) + 1
        y_rb_ids: List[int] = []
        new_class_names = dict(base_class_names)

        for s in rb_str_labels:
            if s not in name_to_id:
                name_to_id[s] = next_id
                new_class_names[next_id] = s
                next_id += 1
            y_rb_ids.append(name_to_id[s])

        y_rb = np.array(y_rb_ids, dtype=np.int64)
        Z_rb_tr, Z_rb_val, y_rb_tr, y_rb_val = _safe_rb_split(Z_rb, y_rb, test_size=0.25, seed=42)

        repeat_factor = max(1, min(10, len(Z_tr_base) // max(1, len(Z_rb_tr) * 5)))
        Z_combined = np.vstack([Z_tr_base, np.tile(Z_rb_tr, (repeat_factor, 1))])
        y_combined = np.concatenate([y_tr_base, np.tile(y_rb_tr, repeat_factor)])

        missing_classes = set(new_class_names.keys()) - set(np.unique(y_combined).tolist())
        unexpected_classes = set(np.unique(y_combined).tolist()) - set(new_class_names)
        if missing_classes or unexpected_classes:
            raise ValueError(f"Label mismatch: missing={missing_classes}, unexpected={unexpected_classes}")

        mbon = TorchLinearMBON(in_features=Z_combined.shape[1], num_classes=len(new_class_names), epochs=20)
        mbon.fit(Z_combined, y_combined)

        base_acc = accuracy_score(y_te_base, mbon.predict(Z_te_base))
        rb_acc = accuracy_score(y_rb_val, mbon.predict(Z_rb_val))
        print(f"Base Test Accuracy: {base_acc:.4f}")
        print(f"RB Validation Accuracy: {rb_acc:.4f}")

    out_bundle = {
        "preprocessor": prep,
        "fly_brain": fly_brain,
        "mbon_clf": mbon,
        "class_names": new_class_names,
        "offsets": offsets,
        "config": {"script": "finetune_rb", "mode": args.mode, "base": args.bundle, "seed": seed},
    }
    Path(args.out_bundle).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out_bundle, args.out_bundle)
    print(f"Дообученная модель сохранена в {args.out_bundle}")


if __name__ == "__main__":
    main()
