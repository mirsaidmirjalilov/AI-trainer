#!/usr/bin/env python
"""Print a leaderboard from experiments/experiment_log.csv and optionally save a chart.

    python compare_runs.py --data-version v1 --exercise squat --plot
    python compare_runs.py --batch 20261206-221500
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="experiments/experiment_log.csv")
    p.add_argument("--data-version")
    p.add_argument("--exercise")
    p.add_argument("--batch", help="only this batch_id")
    p.add_argument("--all-runs", action="store_true", help="don't collapse to latest per model")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()

    df = pd.read_csv(a.log)
    df = df[df["status"] == "ok"]
    for col, val in (("data_version", a.data_version), ("exercise", a.exercise), ("batch_id", a.batch)):
        if val:
            df = df[df[col].astype(str) == val]
    if df.empty:
        raise SystemExit("No matching runs.")
    if not a.all_runs:
        df = df.sort_values("timestamp").groupby(["model", "unit", "window_s", "features"],
                                                  dropna=False).tail(1)
    df = df.sort_values("oof_macro_f1", ascending=False)
    cols = ["model", "unit", "window_s", "features", "oof_macro_f1", "macro_f1_mean",
            "macro_f1_std", "bad_recall", "latency_ms_median", "model_size_kb", "exp_id"]
    print(df[cols].to_string(index=False))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        lab = df["model"] + " " + df["unit"].astype(str) + df["window_s"].fillna("").astype(str)
        ax.barh(lab, df["macro_f1_mean"], xerr=df["macro_f1_std"], color="#4C78A8", capsize=3)
        ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("macro-F1 (mean ± std over subject folds)")
        fig.tight_layout()
        path = Path(a.log).parent / "leaderboard.png"
        fig.savefig(path, dpi=130)
        print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
