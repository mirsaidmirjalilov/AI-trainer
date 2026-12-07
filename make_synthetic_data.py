#!/usr/bin/env python
"""Generate a fake per-frame squat dataset in the team's CSV schema.

Only for testing the pipeline before real MediaPipe data exists - results on it mean nothing.
    python make_synthetic_data.py --subjects 14 --out data/synthetic_squat.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["correct", "shallow_depth", "knees_caving", "back_rounding"]


def simulate_video(rng, subj, label, n_reps, fps):
    rows, frame = [], 0

    def standing(n):
        nonlocal frame
        for _ in range(n):
            rows.append(dict(frame=frame, rep_id=-1, d=0.0)); frame += 1

    standing(int(fps * 0.5))
    for rep in range(n_reps):
        n = int(fps * rng.uniform(1.6, 2.6) * subj["tempo"])
        for i in range(n):
            rows.append(dict(frame=frame, rep_id=rep, d=np.sin(np.pi * i / (n - 1)))); frame += 1
        standing(int(fps * rng.uniform(0.2, 0.6)))
    df = pd.DataFrame(rows)
    d = df["d"].to_numpy()
    T = len(df)

    knee_bottom = (122 if label == "shallow_depth" else 88) + subj["depth"]
    hip_bottom = (68 if label == "back_rounding" else 80) + subj["depth"]
    torso_peak = 58 if label == "back_rounding" else 32
    valgus = 0.35 if label == "knees_caving" else 0.04
    noise = subj["noise"]

    def nz(scale=1.0):
        return rng.normal(0, noise * scale, T)

    knee = 172 - (172 - knee_bottom) * d
    df["angle_knee_l"] = knee + nz()
    df["angle_knee_r"] = knee + subj["asym"] + nz()
    hip = 170 - (170 - hip_bottom) * d
    df["angle_hip_l"] = hip + nz()
    df["angle_hip_r"] = hip + subj["asym"] + nz()
    df["angle_torso"] = 8 + subj["lean"] + (torso_peak + subj["lean"]) * d + nz()
    df["knee_ankle_ratio"] = 1.0 + subj["stance"] - valgus * d + nz(0.004)
    df["angle_ankle_l"] = 95 - 25 * d + nz()
    feat = [c for c in df.columns if c.startswith(("angle_", "knee_"))]
    drop = rng.random(T) < 0.01                       # simulated missed detections
    df.loc[drop, feat] = np.nan
    return df.drop(columns="d")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, default=14)
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/synthetic_squat.csv")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    parts = []
    for s in range(a.subjects):
        subj = dict(depth=rng.normal(0, 9), asym=rng.normal(0, 3), lean=rng.normal(0, 5),
                    stance=rng.normal(0, 0.08), noise=rng.uniform(2, 5), tempo=rng.uniform(0.8, 1.3))
        for k, label in enumerate(LABELS):
            v = simulate_video(rng, subj, label, a.reps, a.fps)
            v.insert(0, "label", label)
            v.insert(0, "exercise", "squat")
            v.insert(0, "video_id", f"S{s:02d}_V{k}")
            v.insert(0, "subject_id", f"S{s:02d}")
            parts.append(v)
    df = pd.concat(parts, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.3f")
    print(f"Wrote {len(df)} frames, {a.subjects} subjects -> {a.out}")


if __name__ == "__main__":
    main()
