import argparse
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import load_custom_rb_folder, load_gtsrb


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Дообучение модели мозга мухи на новых фотографиях знаков РБ"
    )
    parser.add_argument("--bundle", type=str, default="models/fly_brain_bundle.joblib")
    parser.add_argument("--custom-dir", type=str, default="data/custom_rb")
    parser.add_argument(
        "--mode",
        choices=["merge-gtsrb", "rb-only"],
        default="merge-gtsrb",
        help="merge-gtsrb: объединить с GTSRB и переобучить MBON; rb-only: обучить MBON только на знаках РБ",
    )
    parser.add_argument("--subset-10", action="store_true", help="Если merge-gtsrb, использовать 10 классов GTSRB")
    parser.add_argument("--out-bundle", type=str, default="models/fly_brain_rb_bundle.joblib")
    args = parser.parse_args()

    bundle = joblib.load(args.bundle)
    prep = bundle["preprocessor"]
    fly_brain = bundle["fly_brain"]
    base_class_names: Dict[int, str] = bundle["class_names"]

    print(f"Загрузка белорусских знаков из {args.custom_dir}...")
    rb_imgs, rb_str_labels = load_custom_rb_folder(args.custom_dir)
    X_rb_fly = prep.transform_fly(rb_imgs)
    Z_rb = fly_brain.encode(X_rb_fly)

    if args.mode == "rb-only":
        unique_names = sorted(set(rb_str_labels))
        name_to_id = {name: i for i, name in enumerate(unique_names)}
        y_rb = np.array([name_to_id[s] for s in rb_str_labels], dtype=np.int64)
        new_class_names = {i: name for name, i in name_to_id.items()}

        Z_tr, Z_val, y_tr, y_val = train_test_split(
            Z_rb, y_rb, test_size=0.25, stratify=y_rb, random_state=42
        )
        mbon = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(C=0.5, max_iter=500),
        )
        mbon.fit(Z_tr, y_tr)
        preds = mbon.predict(Z_val)
        print(f"Validation Accuracy (RB-only): {accuracy_score(y_val, preds):.4f}")
        print(classification_report(y_val, preds, target_names=unique_names, zero_division=0))
    else:
        print("Загрузка базового GTSRB для совместного дообучения MBON...")
        X_tr_imgs, y_tr_gtsrb, X_te_imgs, y_te_gtsrb, _ = load_gtsrb(
            subset_10=args.subset_10
        )
        Z_tr_gtsrb = fly_brain.encode(prep.transform_fly(X_tr_imgs))
        Z_te_gtsrb = fly_brain.encode(prep.transform_fly(X_te_imgs))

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
        Z_rb_tr, Z_rb_val, y_rb_tr, y_rb_val = train_test_split(
            Z_rb, y_rb, test_size=0.25, stratify=y_rb, random_state=42
        )

        # Увеличиваем вес новых данных РБ дублированием (oversampling), чтобы редкие знаки не потерялись
        repeat_factor = max(1, min(10, len(Z_tr_gtsrb) // max(1, len(Z_rb_tr) * 5)))
        Z_combined = np.vstack([Z_tr_gtsrb, np.tile(Z_rb_tr, (repeat_factor, 1))])
        y_combined = np.concatenate([y_tr_gtsrb, np.tile(y_rb_tr, repeat_factor)])

        mbon = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(C=0.5, max_iter=500),
        )
        mbon.fit(Z_combined, y_combined)

        gtsrb_acc = accuracy_score(y_te_gtsrb, mbon.predict(Z_te_gtsrb))
        rb_acc = accuracy_score(y_rb_val, mbon.predict(Z_rb_val))
        print(f"GTSRB Test Accuracy: {gtsrb_acc:.4f}")
        print(f"RB Validation Accuracy: {rb_acc:.4f}")

    out_bundle = {
        "preprocessor": prep,
        "fly_brain": fly_brain,
        "mbon_clf": mbon,
        "class_names": new_class_names,
    }
    Path(args.out_bundle).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out_bundle, args.out_bundle)
    print(f"Дообученная модель сохранена в {args.out_bundle}")


if __name__ == "__main__":
    main()
