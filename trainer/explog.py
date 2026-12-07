"""Experiment log: one CSV row per (run, model) + a folder of artifacts per run."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

LOG_COLUMNS = [
    "exp_id", "timestamp", "batch_id", "data_version", "data_hash", "exercise", "unit",
    "window_s", "stride_s", "fps", "features", "n_features", "n_samples", "n_subjects",
    "classes", "model", "status", "cv_folds", "macro_f1_mean", "macro_f1_std",
    "oof_macro_f1", "oof_balanced_acc", "oof_accuracy", "bad_recall", "bad_precision",
    "latency_ms_median", "latency_ms_p95", "feature_ms", "model_size_kb", "fit_seconds",
    "best_params", "seed", "git_commit", "notes",
]


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def append_row(log_path: Path, row: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row]).reindex(columns=LOG_COLUMNS)
    df.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


def save_artifacts(run_dir: Path, res: dict, class_names: list[str], bundle: dict,
                   config: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "classification_report.txt").write_text(res["report"])
    cm = pd.DataFrame(res["confusion"], index=[f"true_{c}" for c in class_names],
                      columns=[f"pred_{c}" for c in class_names])
    cm.to_csv(run_dir / "confusion_matrix.csv")
    metrics = {k: v for k, v in res.items()
               if k not in ("final_model", "confusion", "report")}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    joblib.dump(bundle, run_dir / "model.joblib")
    _plot_confusion(run_dir / "confusion_matrix.png", res["confusion"], class_names,
                    title=f"{config['model']}  OOF macro-F1={res['oof_macro_f1']:.3f}")


def _plot_confusion(path: Path, cm: np.ndarray, names: list[str], title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 2, 1.2 * len(names) + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
