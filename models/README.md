# AI Trainer — ML training & evaluation harness

Owner: Mirjalilov Mirsaid (U2310172). This harness trains and compares form-classification models and logs every experiment.
Kirill's neural network should be evaluated through the same harness, so all numbers are comparable.

## Setup
```bash
pip install -r requirements.txt
```

## Quick start (synthetic data, before real data exists)
```bash
python make_synthetic_data.py                          # -> data/synthetic_squat.csv
python run_experiment.py --data data/synthetic_squat.csv --exercise squat \
       --data-version v0_synthetic --notes "pipeline test"
python compare_runs.py --data-version v0_synthetic --plot
```
Synthetic results are meaningless (the classes are easy by construction). They only show the pipeline works.

## Input CSV schema (agree on this with Aleksandr and Salamat)
One row per video frame:

| column | meaning |
|---|---|
| `subject_id` | person ID. **Used for GroupKFold, so the same person is never in both train and test** |
| `video_id` | recording ID |
| `frame` | frame index |
| `exercise` | e.g. `squat`, `pushup` |
| `label` | `correct`, `shallow_depth`, `knees_caving`, … |
| `rep_id` | *(optional)* rep number; `-1` between reps. Needed for `--unit rep` |
| any other **numeric** column | per-frame feature (angles, normalized distances…) |

NaNs (missed MediaPipe detections) are interpolated within each video.

## What `run_experiment.py` does
1. Builds samples: sliding **windows** (`--window 1.0 --stride 0.25` s) or whole **reps** (`--unit rep`).
   Per feature: mean, std, min, max, range, mean/max angular velocity.
2. For each model: **subject-level StratifiedGroupKFold** (outer) plus **GroupKFold grid search** (inner, i.e. nested CV).
3. Metrics: macro-F1 (mean ± std over folds, plus pooled out-of-fold), balanced accuracy,
   **bad-form recall/precision** (any mistake flagged as *some* mistake counts as caught), confusion matrix.
4. Refits the final model on all subjects and measures **single-prediction latency** (median/p95 ms), the feature-extraction
   time, and model size.
5. Appends one row per model to `experiments/experiment_log.csv` and saves
   `experiments/runs/<exp_id>/` with `model.joblib`, `metrics.json`, `config.json`, `classification_report.txt`,
   `confusion_matrix.csv/png`.

Models: `dummy` and `stump` (baselines: majority class / best single threshold rule), `logreg`, `knn`, `svm`, `rf`,
`lgbm`, `xgb`, `mlp`. Select with `--models logreg,svm,rf`.

## Useful runs (ablations)
```bash
--no-search                         # skip grid search, ~10x faster while iterating
--window 0.5 / 1.0 / 2.0            # window-size ablation
--unit rep                          # per-rep evaluation
--features "^angle_"                # only angle features
--exclude "ratio"                   # drop features (e.g. compare with/without normalization columns)
--good-label correct                # which label means "good form"
```
Bump `--data-version` (`v1_6subjects`, `v2_12subjects`, …) every time the dataset changes.
The file hash is logged automatically too.

## Using the model in the web app
```python
from trainer.predict import RealtimePredictor
p = RealtimePredictor("experiments/runs/<exp_id>/model.joblib", smoothing=5)
out = p.push({"angle_knee_l": 95.1, "angle_knee_r": 97.0, ...})   # once per webcam frame
if out and out.label != "correct":
    show_warning(out.label, out.confidence)
```
It buffers frames, predicts every stride, and majority-votes the last N predictions so the warning doesn't flicker.
Train with `--unit window` for live use. The per-frame feature code must be **identical** to Salamat's training-time code.

## Adding Kirill's network
Wrap it in a scikit-learn–style class (`fit(X, y)`, `predict(X)`, optional `predict_proba`, e.g. via `skorch`
for PyTorch) and add one entry to `_registry` in `trainer/models.py`. It then gets the same folds, metrics and log.
A sequence model (LSTM/1D-CNN on raw frames) needs a different input than the window statistics. In that case, reuse
`StratifiedGroupKFold` with the same `seed` and `subject_id` groups so the folds match.

## Caveats to state in the report
- With fewer than ~10 subjects, fold-to-fold variance is large. Report mean ± std, not one number.
- Results hold only for the camera angle and exercise variants that were recorded.
