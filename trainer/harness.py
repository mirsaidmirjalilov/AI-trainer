"""Subject-level cross-validation, nested hyper-parameter search, metrics and latency."""
from __future__ import annotations

import pickle
import time

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold


def fit_with_search(est, grid: dict, X, y, groups, n_jobs: int):
    """Inner GroupKFold grid search (people never leak between inner folds either)."""
    inner_k = min(3, len(np.unique(groups)))
    if not grid or inner_k < 2:
        return clone(est).fit(X, y), {}
    search = GridSearchCV(clone(est), grid, cv=GroupKFold(n_splits=inner_k),
                          scoring="f1_macro", n_jobs=n_jobs, refit=True)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def measure_latency(model, x_one: np.ndarray, n: int = 200) -> tuple[float, float]:
    """Single-sample predict() latency in ms (median, p95) - what the live app pays per call."""
    for _ in range(10):
        model.predict(x_one)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(x_one)
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def evaluate_model(est, grid: dict, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   class_names: list[str], good_idx: int | None, n_splits: int,
                   seed: int, n_jobs: int) -> dict:
    n_subjects = len(np.unique(groups))
    k = min(n_splits, n_subjects)
    if k < 2:
        raise ValueError("Need at least 2 subjects for subject-level cross-validation.")

    outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.full(len(y), -1)
    fold_f1, fold_params = [], []
    t0 = time.perf_counter()
    for tr, te in outer.split(X, y, groups):
        model, params = fit_with_search(est, grid, X[tr], y[tr], groups[tr], n_jobs)
        pred = model.predict(X[te])
        oof[te] = pred
        # macro-F1 over the classes actually present in this test fold
        fold_f1.append(f1_score(y[te], pred, labels=np.unique(y[te]),
                                average="macro", zero_division=0))
        fold_params.append(params)
    cv_seconds = time.perf_counter() - t0

    labels = list(range(len(class_names)))
    res = {
        "cv_folds": k,
        "macro_f1_mean": float(np.mean(fold_f1)),
        "macro_f1_std": float(np.std(fold_f1)),
        "fold_f1": [round(f, 4) for f in fold_f1],
        # pooled out-of-fold metrics = headline numbers
        "oof_macro_f1": float(f1_score(y, oof, labels=labels, average="macro", zero_division=0)),
        "oof_accuracy": float(accuracy_score(y, oof)),
        "oof_balanced_acc": float(balanced_accuracy_score(y, oof)),
        "confusion": confusion_matrix(y, oof, labels=labels),
        "report": classification_report(y, oof, labels=labels, target_names=class_names,
                                        zero_division=0, digits=3),
        "fold_params": fold_params,
        "fit_seconds": round(cv_seconds, 2),
        "bad_recall": None, "bad_precision": None,
    }
    if good_idx is not None:
        # Safety view: any wrong-form rep flagged as *some* mistake counts as caught.
        true_bad, pred_bad = y != good_idx, oof != good_idx
        res["bad_recall"] = float((true_bad & pred_bad).sum() / max(true_bad.sum(), 1))
        res["bad_precision"] = float((true_bad & pred_bad).sum() / max(pred_bad.sum(), 1))

    # Final model on ALL subjects -> this is the one exported to the web app
    final, final_params = fit_with_search(est, grid, X, y, groups, n_jobs)
    res["final_model"] = final
    res["final_params"] = final_params
    res["latency_ms_median"], res["latency_ms_p95"] = measure_latency(final, X[:1])
    res["model_size_kb"] = round(len(pickle.dumps(final)) / 1024, 1)
    return res
