"""Live inference for the web app: feed one frame of features at a time, get a smoothed label.

    from trainer.predict import RealtimePredictor
    p = RealtimePredictor("experiments/runs/<exp_id>/model.joblib", smoothing=5)
    for frame_features in stream:          # dict {"angle_knee_l": 95.2, ...}
        out = p.push(frame_features)
        if out and out.label != "correct": show_warning(out.label)
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from .features import window_stats


@dataclass
class Prediction:
    label: str            # smoothed over the last N predictions (use this in the UI)
    raw_label: str        # this window only
    confidence: float | None


class RealtimePredictor:
    def __init__(self, bundle_path: str, smoothing: int = 5):
        b = joblib.load(bundle_path)
        if b["unit"] != "window":
            raise ValueError("Live prediction needs a model trained with --unit window.")
        self.model = b["pipeline"]
        self.classes = b["classes"]
        self.cols = b["feature_columns"]
        self.fps = b["fps"]
        self.window = b["window_frames"]
        self.stride = b["stride_frames"]
        self.buf: deque = deque(maxlen=self.window)
        self.hist: deque = deque(maxlen=smoothing)
        self._since = 0
        self.last: Prediction | None = None

    def push(self, frame) -> Prediction | None:
        if isinstance(frame, Mapping):
            vec = [frame.get(c, np.nan) for c in self.cols]
        else:
            vec = list(np.asarray(frame, dtype=float))
        self.buf.append(vec)
        self._since += 1
        if len(self.buf) < self.window or self._since < self.stride:
            return self.last
        self._since = 0
        arr = pd.DataFrame(np.array(self.buf, dtype=float)).interpolate(
            limit_direction="both").to_numpy()
        if np.isnan(arr).any():                 # person not visible for the whole window
            return self.last
        x = window_stats(arr, self.fps)[None, :]
        idx = int(self.model.predict(x)[0])
        conf = None
        if hasattr(self.model, "predict_proba"):
            conf = float(self.model.predict_proba(x)[0].max())
        self.hist.append(idx)
        smoothed = Counter(self.hist).most_common(1)[0][0]
        self.last = Prediction(self.classes[smoothed], self.classes[idx], conf)
        return self.last

    def reset(self) -> None:
        self.buf.clear(); self.hist.clear(); self._since = 0; self.last = None
