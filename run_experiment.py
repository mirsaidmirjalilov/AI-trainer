#!/usr/bin/env python
"""Train + evaluate several models with subject-level CV and log everything.

Example:
    python run_experiment.py --data data/synthetic_squat.csv --exercise squat \
        --data-version v0_synthetic --notes "first pipeline test"
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from trainer import explog
from trainer.features import (build_reps, build_windows, check_schema,
                              select_feature_columns, window_stats)
from trainer.harness import evaluate_model
from trainer.models import DEFAULT_MODELS, get_models


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", required=True, help="per-frame CSV")
    p.add_argument("--exercise", default=None, help="filter on the 'exercise' column")
    p.add_argument("--unit", choices=["window", "rep"], default="window")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--window", type=float, default=1.0, help="window length, seconds")
    p.add_argument("--stride", type=float, default=0.25, help="window stride, seconds")
    p.add_argument("--min-purity", type=float, default=0.8)
    p.add_argument("--features", default=None, help="regex: keep only matching columns")
    p.add_argument("--exclude", default=None, help="regex: drop matching columns")
    p.add_argument("--models", default="all", help=f"comma list or 'all' ({','.join(DEFAULT_MODELS)})")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--no-search", action="store_true",
                   help="skip hyper-parameter grid search (much faster, for quick iterations)")
    p.add_argument("--good-label", default="correct")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--data-version", default="unversioned")
    p.add_argument("--notes", default="")
    p.add_argument("--out", default="experiments")
    return p.parse_args()


def main():
    a = parse_args()
    np.random.seed(a.seed)
    warnings.filterwarnings("ignore", category=UserWarning)

    df = pd.read_csv(a.data)
    check_schema(df)
    if a.exercise:
        df = df[df["exercise"] == a.exercise]
        if df.empty:
            raise SystemExit(f"No rows for exercise '{a.exercise}'")
        
    df = df[df["label"].notna() & (df["label"].astype(str).str.strip() != "")].reset_index(drop=True)
    
    cols = select_feature_columns(df, a.features, a.exclude)

    s = (build_windows(df, cols, a.fps, a.window, a.stride, a.min_purity)
         if a.unit == "window" else build_reps(df, cols, a.fps))
    le = LabelEncoder().fit(s.y)
    y = le.transform(s.y)
    classes = [str(c) for c in le.classes_]
    good_idx = classes.index(a.good_label) if a.good_label in classes else None
    X, groups = s.X.to_numpy(), s.groups

    # feature-extraction cost per prediction (live app does this every stride)
    w = max(2, int(round(a.window * a.fps)))
    dummy_win = np.random.rand(w, len(cols))
    t = []
    for _ in range(200):
        t0 = time.perf_counter(); window_stats(dummy_win, a.fps); t.append(time.perf_counter() - t0)
    feature_ms = float(np.median(t) * 1000)

    n_subj = len(np.unique(groups))
    print(f"\nData: {len(y)} {a.unit}s | {n_subj} subjects | {X.shape[1]} features "
          f"({len(cols)} per-frame cols) | classes: {{c: int(n) for c, n in zip(classes, np.bincount(y))}}")
    if n_subj < 8:
        print(f"WARNING: only {n_subj} subjects - CV estimates will be very noisy.")

    names = DEFAULT_MODELS if a.models == "all" else [m.strip() for m in a.models.split(",")]
    models = get_models(names, a.seed)
    out = Path(a.out)
    log_path = out / "experiment_log.csv"
    batch_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    data_hash = explog.file_hash(a.data)
    commit = explog.git_commit()
    rows = []

    for name, (est, grid) in models.items():
        exp_id = f"{batch_id}-{name}-{uuid.uuid4().hex[:4]}"
        if a.no_search:
            grid = {}
        print(f"\n> {name:7s} ...", end=" ", flush=True)
        base = {
            "exp_id": exp_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
            "batch_id": batch_id, "data_version": a.data_version, "data_hash": data_hash,
            "exercise": a.exercise or "all", "unit": a.unit,
            "window_s": a.window if a.unit == "window" else "", "stride_s": a.stride if a.unit == "window" else "",
            "fps": a.fps, "features": a.features or "all", "n_features": X.shape[1],
            "n_samples": len(y), "n_subjects": n_subj, "classes": "|".join(classes),
            "model": name, "seed": a.seed, "git_commit": commit, "notes": a.notes,
        }
        try:
            res = evaluate_model(est, grid, X, y, groups, classes, good_idx,
                                 a.folds, a.seed, a.n_jobs)
        except Exception as e:  # keep the batch going, but log the failure
            print(f"FAILED: {e}")
            explog.append_row(log_path, {**base, "status": f"failed: {e}"[:200]})
            continue

        row = {**base, "status": "ok",
               **{k: (round(res[k], 4) if isinstance(res[k], float) else res[k]) for k in (
                   "cv_folds", "macro_f1_mean", "macro_f1_std", "oof_macro_f1", "oof_balanced_acc",
                   "oof_accuracy", "bad_recall", "bad_precision", "latency_ms_median",
                   "latency_ms_p95", "model_size_kb", "fit_seconds")},
               "feature_ms": round(feature_ms, 4),
               "best_params": json.dumps(res["final_params"])}
        explog.append_row(log_path, row)
        rows.append(row)

        bundle = {"pipeline": res["final_model"], "classes": classes, "feature_columns": cols,
                  "unit": a.unit, "fps": a.fps, "window_frames": w,
                  "stride_frames": max(1, int(round(a.stride * a.fps))),
                  "good_label": a.good_label, "exp_id": exp_id}
        explog.save_artifacts(out / "runs" / exp_id, res, classes, bundle,
                              {**vars(a), "model": name, "exp_id": exp_id, "feature_columns": cols})
        br = f"{res['bad_recall']:.3f}" if res["bad_recall"] is not None else "n/a"
        print(f"macro-F1 {res['macro_f1_mean']:.3f} ± {res['macro_f1_std']:.3f} | "
              f"bad-recall {br} | {res['latency_ms_median']:.2f} ms")

    if rows:
        board = (pd.DataFrame(rows)[["model", "oof_macro_f1", "macro_f1_mean", "macro_f1_std",
                                     "bad_recall", "oof_balanced_acc", "latency_ms_median",
                                     "model_size_kb", "exp_id"]]
                 .sort_values("oof_macro_f1", ascending=False))
        print("\n=== Leaderboard (subject-level CV) ===")
        print(board.to_string(index=False))
        print(f"\nLog: {log_path}   Artifacts: {out / 'runs'}/<exp_id>/")


if __name__ == "__main__":
    main()
