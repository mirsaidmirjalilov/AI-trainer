# AI Trainer — Real-Time Exercise Form Correction

An end-to-end computer vision and machine learning system that analyzes exercise technique in real time via webcam and provides instant corrective feedback and repetition counting. Built for the **Artificial Intelligence (SOC4040)** course at **Inha University in Tashkent (IUT)**.

Supported exercises:
* **Squats (`squat`)**: `correct`, `shallow_depth`, `back_rounding`, etc.
* **Standing Biceps Curls (`bicep_curl`)**: `correct`, `incomplete_flexion`, `incomplete_extension`

---

## Quick Start (Installation & Running)

### 1. Clone and Install Dependencies
Requires **Python 3.10+**. Run all commands from the repository root:

```bash
git clone [https://github.com/mirsaidmirjalilov/AI-trainer.git](https://github.com/mirsaidmirjalilov/AI-trainer.git)
cd AI-trainer

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Live Demo App (Inference Only)
The web application loads pre-trained model weights from disk and runs real-time webcam inference without retraining:

```bash
streamlit run app/app.py
```

* Select the target exercise (`squat` or `bicep_curl`) in the sidebar and stand in a clear side view.
* If no trained artifact is selected, point the app to a saved checkpoint under `experiments/runs/<exp_id>/model.joblib`.

### 3. Build Dataset & Train Models (Full Pipeline)

**A. Extract features from raw labeled videos:**
Place videos in `raw_videos/<exercise>/<label>/<subject_id>_<clip>.mp4` and run:
```bash
python scripts/build_dataset.py --raw-dir raw_videos --out data/features_v1.csv
```

**B. Train and benchmark all models (including custom PyTorch MLP):**
```bash
python run_experiment.py --data data/features_v1.csv --exercise bicep_curl --data-version v1_biceps
python compare_runs.py --data-version v1_biceps --plot
```

**C. Offline pipeline & geometry verification (no videos required):**
```bash
python -m preprocessing.test_audit
python make_synthetic_data.py
python run_experiment.py --data data/synthetic_squat.csv --exercise squat --no-search --data-version v0_synthetic
```

---

## System Architecture

```text
Webcam / Raw Video (.mp4)
        │
        ▼
┌───────────────────────────────┐
│  1. Pose Landmark Extraction  │  MediaPipe Pose (33 body landmarks in image space)
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  2. Biomechanical Features    │  Scale- & translation-invariant joint angles & ratios
│     (preprocessing/)          │  (knee/hip/torso lean for squats; elbow/arm/wrist for curls)
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  3. Temporal Windowing        │  Sliding windows (1.0s window, 0.25s stride)
│     (trainer/features.py)     │  7 stats/feature: mean, std, min, max, range, vel_mean, vel_max
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  4. Classification Models     │  Custom PyTorch MLP (PoseMLPNet) vs. 9 baselines
│     (trainer/)                │  Evaluated with subject-level StratifiedGroupKFold CV
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│  5. Live Streamlit UI         │  Majority-vote prediction smoothing + FSM rep counter
│     (app/app.py)              │  Real-time posture alerts & visibility checks
└───────────────────────────────┘
```

---

## Key Methodology & Anti-Leakage Guarantees

* **Scale & Translation Invariance:** Raw pixel coordinates are converted into interior joint angles and limb-normalized ratios so predictions remain invariant to camera distance and athlete height.
* **Zero Data Leakage (`StratifiedGroupKFold`):** Cross-validation splits strictly by `subject_id` — frames or windows from the same person never appear in both training and test folds.
* **Fit on Train, Transform on Test:** All feature scalers (`StandardScaler`) and hyperparameters (nested `GroupKFold` grid search) are fitted exclusively inside training folds via `scikit-learn` pipelines.
* **No Training-Serving Skew:** The live Streamlit app calls the exact same `extract_features()` and window aggregation functions used during offline dataset generation.

---

## Repository Structure

```text
AI-trainer/
├── app/
│   └── app.py                      # Streamlit real-time webcam trainer & rep counter
├── preprocessing/
│   ├── feature_engineering.py      # Joint angle & ratio formulas (squat & bicep_curl)
│   ├── prepare_dataset.py          # JSONL landmark-to-CSV converter & frame rejection log
│   ├── split_and_scale.py          # Group-aware train/test splitter
│   ├── test_audit.py               # Numerical & geometric unit tests (16,000 synthetic poses)
│   └── README.md                   # Detailed feature definitions & geometry audit docs
├── scripts/
│   └── build_dataset.py            # Batch video (.mp4) to labeled feature CSV builder
├── trainer/
│   ├── torch_mlp.py                # Custom PyTorch MLP (PoseMLPNet + sklearn wrapper)
│   ├── models.py                   # Model registry (dummy, stump, logreg, knn, svm, rf, lgbm, xgb, mlp, torch_mlp)
│   ├── features.py                 # Sliding-window / per-rep statistical feature aggregation
│   ├── harness.py                  # Nested subject-level CV, latency & model-size benchmarking
│   └── predict.py                  # RealtimePredictor with sliding buffer & majority-vote smoothing
├── run_experiment.py               # Main CLI entry point for training and logging experiments
├── compare_runs.py                 # Leaderboard aggregator and comparison plotter
├── make_synthetic_data.py          # Synthetic dataset generator for pipeline smoke tests
└── requirements.txt                # Consolidated project dependencies
```

---

## Models & Evaluation Metrics

All models are evaluated under identical subject-level cross-validation folds and logged to `experiments/experiment_log.csv`:

* **Baselines:** `dummy` (majority class), `stump` (single threshold rule), `logreg`, `knn`, `svm` (RBF), `rf`, `lgbm`, `xgb`, `mlp` (scikit-learn).
* **Custom Deep Learning Model (`torch_mlp`):** A PyTorch Multi-Layer Perceptron (`Linear -> BatchNorm1d -> ReLU -> Dropout`) trained with `AdamW` and `CrossEntropyLoss`, wrapped as a scikit-learn estimator for seamless pipeline integration.
* **Primary Metrics:**
  * **Macro F1-score** (mean ± std across subject folds) — treats all technique error classes equally regardless of class imbalance.
  * **Bad-Form Recall** — prioritizes catching injury-prone form mistakes (minimizing False Negatives).
  * **Inference Latency (ms) & Model Size (KB)** — ensures sub-millisecond frame inference for smooth real-time webcam feedback.

---

## Team & Contributions

| Member | Role & Components |
|---|---|
| **Aleksandr** | Dataset collection, video labeling protocol, batch dataset builder (`scripts/build_dataset.py`), and EDA |
| **Salamat Minajev** (`U2310168`) | Pose geometry, biomechanical feature engineering, group splitting, and numerical audit (`preprocessing/`) |
| **Mirjalilov Mirsaid** (`U2310172`) | Window aggregation, nested subject-level CV harness, classical ML baselines, and experiment logging (`trainer/`, `run_experiment.py`) |
| **Kirill** | Custom PyTorch MLP architecture (`trainer/torch_mlp.py`), live Streamlit web app, prediction smoothing, and rep counter (`app/app.py`) |

---

## Third-Party Libraries & Honest Disclosure

* **Google MediaPipe Pose** is used strictly as a pretrained landmark detector to extract 2D/3D body keypoints from video frames.
* **OpenCV, PyTorch, scikit-learn, LightGBM, XGBoost, and Streamlit** are used as underlying ML/UI frameworks.
* All biomechanical feature formulas, dataset processing scripts, subject-level evaluation harness, custom `PoseMLPNet` architecture, repetition state machine, and Streamlit interface were designed and implemented from scratch by the team.
