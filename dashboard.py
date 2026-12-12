import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from PIL import Image

from src.fly_model import TorchLinearMBON  # noqa: F401 (нужно для загрузки joblib-бандла)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_BUNDLE = ROOT_DIR / "models" / "fly_brain_bundle.joblib"
RESULTS_DIR = ROOT_DIR / "results"
STATIC_DIR = ROOT_DIR / "static"

_BUNDLE_CACHE: Dict[str, Any] = {}


def get_bundle() -> Dict[str, Any]:
    if not MODELS_BUNDLE.exists():
        return {}
    mtime = MODELS_BUNDLE.stat().st_mtime
    if _BUNDLE_CACHE.get("mtime") != mtime:
        _BUNDLE_CACHE["bundle"] = joblib.load(MODELS_BUNDLE)
        _BUNDLE_CACHE["mtime"] = mtime
    return _BUNDLE_CACHE.get("bundle", {})


def _array_to_png_b64(arr: np.ndarray, scale: int = 4) -> str:
    arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr_u8)
    img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_status_payload() -> Dict[str, Any]:
    bundle = get_bundle()
    metrics = {}
    if (RESULTS_DIR / "metrics.json").exists():
        metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    ablation = {}
    if (RESULTS_DIR / "ablation.json").exists():
        ablation = json.loads((RESULTS_DIR / "ablation.json").read_text(encoding="utf-8"))

    training_status = {"state": "idle", "stage": "Готово / Ожидание", "progress": 100}
    if (RESULTS_DIR / "training_status.json").exists():
        try:
            training_status = json.loads((RESULTS_DIR / "training_status.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    connectome = {}
    if (RESULTS_DIR / "connectome_metrics.json").exists():
        try:
            connectome = json.loads((RESULTS_DIR / "connectome_metrics.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    rb_dir = ROOT_DIR / "data" / "custom_rb"
    rb_classes = 0
    rb_images = 0
    if rb_dir.exists():
        for d in rb_dir.iterdir():
            if d.is_dir():
                rb_classes += 1
                rb_images += sum(1 for f in d.iterdir() if f.is_file())

    fly_brain = bundle.get("fly_brain")
    class_names = bundle.get("class_names", {})
    bundle_config = bundle.get("config", {})
    bundle_metrics = bundle.get("metrics")
    if bundle and not bundle_metrics and metrics:
        # Подбираем метрику только для загруженного бандла (без смешивания разных бенчмарков)
        if len(class_names) > 50:
            expected_key = f"Fly Brain Spiking ({len(class_names)} EU+CIS)"
            if expected_key in metrics:
                bundle_metrics = {"name": expected_key, **metrics[expected_key]}
        elif bundle_config.get("script") == "src.train_eval":
            use_spiking = bool(getattr(fly_brain, "use_spiking", False))
            expected_key = "Fly Brain (Spiking LIF)" if use_spiking else "Fly Brain (MB k-WTA)"
            if expected_key in metrics:
                bundle_metrics = {"name": expected_key, **metrics[expected_key]}

    return {
        "model_loaded": bool(bundle),
        "n_kc": getattr(fly_brain, "n_kc", 0),
        "k_in": getattr(fly_brain, "k_in", 0),
        "sparsity": getattr(fly_brain, "sparsity", 0.0),
        "num_classes": len(class_names),
        "active_config": {
            "script": bundle_config.get("script", ""),
            "dataset": bundle_config.get("dataset", ""),
            "seed": bundle_config.get("seed"),
            "run_id": bundle_config.get("run_id", ""),
        },
        "active_metrics": bundle_metrics or {},
        "metrics": metrics,
        "ablation": ablation,
        "training_status": training_status,
        "connectome": connectome,
        "rb_custom": {"classes": rb_classes, "images": rb_images},
        "charts": {
            "comparison": (RESULTS_DIR / "comparison.png").exists(),
            "ablation": (RESULTS_DIR / "ablation_study.png").exists(),
            "tsne": (RESULTS_DIR / "kc_activations_tsne.png").exists(),
            "confusion": (RESULTS_DIR / "confusion_matrix.png").exists(),
        },
    }


def predict_image(img_b64: str) -> Dict[str, Any]:
    bundle = get_bundle()
    if not bundle:
        return {"error": "Модель не найдена. Сначала запустите python -m src.train_eval"}

    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(img_b64)
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    prep = bundle["preprocessor"]
    fly_brain = bundle["fly_brain"]
    mbon = bundle["mbon_clf"]
    class_names = bundle["class_names"]

    # Предобработка и визуализация слоёв глаза мухи
    rgb = prep._resize_to_array(img)
    optic = prep._compute_optic_lobe(rgb)  # (H, W, 6): ON, OFF, 4 edges
    X_fly = prep.transform_fly([img])

    Z = fly_brain.encode(X_fly)
    active_kc = int(np.count_nonzero(Z[0]))

    probs = mbon.predict_proba(Z)[0]
    classes = mbon.classes_
    top_idx = np.argsort(probs)[::-1][:5]
    top_preds = [
        {
            "id": int(classes[i]),
            "name": class_names.get(int(classes[i]), str(classes[i])),
            "prob": float(probs[i]),
        }
        for i in top_idx
    ]

    # Картинки для визуализации: Омматидии RGB, Ламина ON/OFF (R=OFF, G=ON), Лобула (сумма границ)
    on_off_vis = np.stack([optic[:, :, 1], optic[:, :, 0], np.zeros_like(optic[:, :, 0])], axis=-1)
    edges_vis = np.clip(np.mean(optic[:, :, 2:], axis=-1) * 2.0, 0.0, 1.0)

    return {
        "top_predictions": top_preds,
        "activity_definition": "neurons firing at least once over simulation" if getattr(fly_brain, "use_spiking", False) else "nonzero rate features",
        "active_kc": active_kc,
        "total_kc": int(fly_brain.n_kc),
        "active_pct": round(100.0 * active_kc / max(1, fly_brain.n_kc), 2),
        "views": {
            "ommatidia": _array_to_png_b64(rgb, scale=5),
            "lamina_on_off": _array_to_png_b64(on_off_vis, scale=5),
            "lobula_edges": _array_to_png_b64(edges_vis, scale=5),
        },
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(404, "Not Found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            self._send_file(STATIC_DIR / "dashboard.html", "text/html; charset=utf-8")
        elif path == "/api/status":
            self._send_json(build_status_payload())
        elif path.startswith("/results/") and path.endswith(".png"):
            fname = Path(path).name
            self._send_file(RESULTS_DIR / fname, "image/png")
        else:
            self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/predict":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
                res = predict_image(req.get("image", ""))
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, status=400)
        else:
            self.send_error(404, "Not Found")

    def log_message(self, format: str, *args: Any) -> None:
        pass


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"Fly Brain Dashboard запущен: http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
