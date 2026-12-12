import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.connectome_model import FlyConnectomeBrain
from src.dataset import load_gtsrb
from src.preprocessing import OmmatidiaPreprocessor
from src.run_utils import make_logistic_regression, save_isolated_run


def eval_reservoir(name: str, brain: FlyConnectomeBrain, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray):
    t0 = time.time()
    Z_tr = brain.encode(X_tr)
    Z_te = brain.encode(X_te)
    mean_rate = float(Z_te.mean())
    active_frac = float((Z_te > 0).mean())

    clf = make_pipeline(StandardScaler(with_mean=False), make_logistic_regression(alpha=2.0, max_iter=500))
    clf.fit(Z_tr, y_tr)
    preds = clf.predict(Z_te)
    acc = float(accuracy_score(y_te, preds))
    f1 = float(f1_score(y_te, preds, average="macro"))
    dt = time.time() - t0
    print(
        f"[{name}] Neuron-pair edges: {brain.n_connections:,} (Exc: {brain.n_exc:,}, Inh: {brain.n_inh:,}) | "
        f"Mean firing rate: {mean_rate:.4f} | Active neurons: {active_frac*100:.1f}% | "
        f"Acc: {acc:.4f} | Macro F1: {f1:.4f} ({dt:.1f}s)"
    )
    return {
        "accuracy": acc,
        "macro_f1": f1,
        "n_connections": brain.n_connections,
        "absolute_connectivity_weight": brain.absolute_connectivity_weight,
        "rewired_fraction": brain.rewired_fraction,
        "n_excitatory": brain.n_exc,
        "n_inhibitory": brain.n_inh,
        "active_pct": round(active_frac * 100, 2),
        "mean_rate": round(mean_rate, 6),
        "activity_definition": "mean positive sample-neuron activation fraction in Z_te",
    }


def main() -> None:
    print("Загрузка 10 классов GTSRB для теста реального коннектома FlyWire v783...")
    X_tr_imgs, y_tr, X_te_imgs, y_te, _ = load_gtsrb(subset_10=True)
    prep = OmmatidiaPreprocessor(image_size=28)
    X_tr_fly = prep.transform_fly(X_tr_imgs)
    X_te_fly = prep.transform_fly(X_te_imgs)

    real_brain = FlyConnectomeBrain(input_dim=X_tr_fly.shape[1], n_neurons=12000, shuffle_edges=False)
    real_res = eval_reservoir("FlyWire v783 Connectome", real_brain, X_tr_fly, y_tr, X_te_fly, y_te)

    shuffled_brain = FlyConnectomeBrain(input_dim=X_tr_fly.shape[1], n_neurons=12000, shuffle_edges=True)
    shuf_res = eval_reservoir("Shuffled Connectome (control)", shuffled_brain, X_tr_fly, y_tr, X_te_fly, y_te)

    no_rec_brain = FlyConnectomeBrain(input_dim=X_tr_fly.shape[1], n_neurons=12000, no_recurrence=True)
    no_rec_res = eval_reservoir("No-Recurrence (control)", no_rec_brain, X_tr_fly, y_tr, X_te_fly, y_te)

    payload = {
        "FlyWire v783 Connectome": real_res,
        "Shuffled Connectome": shuf_res,
        "No-Recurrence Control": no_rec_res,
    }
    out_path = Path("results/connectome_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_isolated_run(
        "connectome",
        config={"script": "src.eval_connectome", "dataset": "gtsrb_subset_10", "n_neurons": 12000, "seed": 42},
        metrics=payload,
    )
    print(f"Сохранено в {out_path}")


if __name__ == "__main__":
    main()
