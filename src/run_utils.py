import importlib.metadata
import inspect
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from sklearn.linear_model import LogisticRegression


def make_logistic_regression(alpha: float = 2.0, max_iter: int = 500) -> LogisticRegression:
    """Создаёт LogisticRegression с поддержкой alpha (sklearn>=1.10) и fallback на C=1/alpha (<1.10)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=alpha, max_iter=max_iter)
    return LogisticRegression(C=1.0 / alpha, max_iter=max_iter)


def _git_commit(root: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _package_versions() -> Dict[str, str]:
    pkgs = ("numpy", "scipy", "scikit-learn", "torch", "torchvision", "pandas", "pyarrow", "pillow", "joblib")
    versions: Dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def save_isolated_run(
    run_name: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    results_dir: Path = Path("results"),
    run_id: Optional[str] = None,
) -> Path:
    """Сохраняет конфигурацию и метрики запуска в изолированную директорию results/runs/<run_id>/."""
    now = datetime.now(timezone.utc)
    resolved_id = run_id or f"{now.strftime('%Y%m%dT%H%M%SZ')}_{run_name}"
    run_dir = results_dir / "runs" / resolved_id
    run_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parent.parent
    full_config = {
        "run_id": resolved_id,
        "timestamp_utc": now.isoformat(),
        "git_commit": _git_commit(root),
        "packages": _package_versions(),
        **config,
    }
    (run_dir / "config.json").write_text(json.dumps(full_config, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir
