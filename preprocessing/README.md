# AI Trainer · Squat and biceps curl feature engineering

Salamat Minajev · U2310168 · INHA University in Tashkent

This module computes frame-level features for side-view squats and standing biceps curls. Select the exercise in the app or with `--exercise`. The webcam and the dataset preparation script use the same geometry. Each prepared CSV contains the features for one exercise, the side measured and any supplied form label.

Run the commands below from the repository root. The splitter uses the team's filename `split_and_scale.py`; fit any model-specific scaler on the training partition only.

## Standing biceps curl

Use `bicep_curl` as the exercise ID. Supply the shoulder, elbow, wrist and hip of the working arm. For a one-arm curl specify the person's anatomical left or right arm with `--side`, or include `"active_side": "right"` (or `"left"`) per input frame. The CLI side overrides the annotation. Auto mode chooses the most visible side and can select a resting arm. Keep the camera level with a side view. These features measure pose; training labels come from the team.

| Model column, in order | Definition |
|---|---|
| `elbow_angle_deg` | Shoulder–elbow–wrist interior angle. An extended arm is 180°, a right angle is 90°. |
| `upper_arm_torso_angle_deg` | Angle between shoulder→hip and shoulder→elbow. An upper arm aligned down the torso gives 0°. |
| `torso_lean_deg` | Angle between hip→shoulder and the upward image vertical. |
| `wrist_height_ratio` | Vertical height of the wrist above the elbow divided by projected arm length. Positive above and negative below. |
| `elbow_torso_offset_ratio` | Shortest distance from the elbow to the infinite shoulder–hip line, divided by projected arm length. |

Projected arm length is shoulder–elbow length plus elbow–wrist length. Squats remain the default exercise, including for older JSONL files. Old squat exports that contain only leg and torso points require fresh landmarks from the original footage to measure curls. The video adapter now exports both elbows and wrists in addition to the original eight points.

```powershell
# Offline example (synthetic, no packages required)
python -m preprocessing.prepare_dataset preprocessing/example/curl/landmarks.jsonl --exercise bicep_curl --out output/curl
python -m preprocessing.split_and_scale output/curl/features.csv --out output/curl_split

# Team video, with the video dependencies installed
python -m preprocessing.run_demo data/curl_01.mp4 --exercise bicep_curl --side right --subject-id P01 --out output/curl_01
```

## Train/test split

`split_and_scale.py` writes `train.csv` and `test.csv` with every original row. The default test share is 20% of independent groups, rounded to a whole number with at least one group in each partition. Long videos may change the percentage of frames. The script groups by participant when IDs are available, or by recording when every participant ID is unknown. A split by recording cannot establish performance on new people. Recordings need globally unique IDs across the input files. Use at least two independent groups.

```powershell
python -m preprocessing.split_and_scale output/squats/features.csv output/curls/features.csv --test-size 0.2 --seed 42 --out output/split
```

For both exercises together, supply both prepared files to one split to keep participants together across exercises. The combined header includes both feature sets; an exercise-specific column is empty for the other exercise. Select rows by `exercise` and use `FEATURES_BY_EXERCISE[exercise]` to select model inputs. For one exercise, supply a single CSV. An explicit `--group-by video_id` allows a recording-level split. Partially known subject IDs are inherited within the same video for grouping; if entire recordings are unidentified, auto mode asks for completed IDs or an explicit video-level split.

The same seed and group IDs give the same assignment independent of input order. Every label is preserved, including blanks, and the script prints class counts. Use reviewed labels for supervised learning. Check class coverage before evaluating and fit scalers on the training partition only. The synthetic example contains five mock participant IDs for testing the split.

## Run the public video on Windows

Open the repository and double-click **preprocessing/RunDemo.cmd**. The launcher uses uv to obtain Python 3.11 and install the pinned dependencies in isolation. The first run requires internet. It downloads the 7.1-second FitnessScape clip to `downloads/`, processes it and prints the output path. A subsequent run can reuse the download. To use a team video, drag one video onto the launcher or use the commands below.

From the repository root in PowerShell, a manual run with uv is:

```powershell
uv python install 3.11
uv run --managed-python --no-project --python 3.11 --with-requirements requirements.txt python -m preprocessing.run_demo
```

If you already have Python 3.11 and prefer pip:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m preprocessing.run_demo
.\.venv\Scripts\python.exe -m preprocessing.run_demo "path\to\team_video.mp4" --video-id squat_01 --subject-id P01 --out output\squat_01
```

If Wikimedia cannot be reached automatically, use **Original file** on the source page below and drag the downloaded WebM onto RunDemo.cmd.

## Files for the team

| File | Purpose |
|---|---|
| `feature_engineering.py` | Shared feature calculation for training and webcam inference. No third-party dependencies. |
| `prepare_dataset.py` | Converts landmark files to the feature and rejection tables. No third-party dependencies. |
| `split_and_scale.py` | Produces reproducible train and test CSVs using independent groups. No third-party dependencies. |
| `test_audit.py` | Repeats the independent numerical audit. Python alone runs the geometry checks. Installing OpenCV enables one additional video-decoding test. |
| `run_demo.py` | Standalone video adapter for testing before the team's extractor is available. |
| `example/` | Input, expected features and rejected frames for an offline **synthetic geometry check**. |
| `output/fitnessscape_squat/landmarks.jsonl` | Generated by the video run. Unprocessed image coordinates for up to twelve points (or an empty pose). |
| `output/fitnessscape_squat/features.csv` | Generated by the video run. One row per accepted frame. The demo label is blank. |
| `output/fitnessscape_squat/rejected_frames.csv` | Generated by the video run. Source frame IDs and reasons. |

## Input agreement with Aleksandr

Use one JSON object per frame, one object per line. Each object carries a unique pair of `video_id` and zero-based `frame`, the decoded image `width` and `height`, and a `landmarks` object. Optional fields include `subject_id`, `time_ms`, `time_source` and `label`. See `example/landmarks.jsonl` for complete rows. The video adapter uses the decoder's advancing position in milliseconds. When the position is unavailable or stalls, it advances by one nominal frame interval when FPS is known. Both CSVs carry the time source in the `time_source` column (`decoder`, `fps_estimate`, `unavailable`, or `input` for externally supplied times of unspecified provenance).

Landmark names use `left_` or `right_` followed by `shoulder`, `hip`, `knee`, `ankle`, `elbow` or `wrist`. Only the four points used by the selected exercise are required on the measured side. Each point has normalized image `x`, `y` and `visibility`. Supply an empty object for an undetected pose. If the team already has MediaPipe's 33 image landmarks in memory, call `named_landmarks(points)` to convert them. Use the original, unmirrored input and its dimensions.

Copy human annotations onto the frames they actually describe. Keep labels empty for unknown frames. If an annotation describes a whole repetition, keep the repetition's boundaries separately and train or evaluate at that level. A neutral standing frame occurs in both successful and flawed repetitions.

Build one dataset from multiple labeled recordings:

```powershell
python -m preprocessing.prepare_dataset data/squat_01.jsonl data/squat_02.jsonl --out output/team
```

Use different output folders for different experiments. A rerun into the same folder replaces its CSVs. Duplicate video/frame pairs cause an error.

## Squat features and shared cleaning

For each candidate side, image coordinates are converted to pixels using `(x * width, y * height)` so both axes have the same units. The projected leg length is the sum of the hip-to-knee and knee-to-ankle distances. Dividing a distance by this sum cancels uniform scale changes in the image.

| Column (model order) | Definition |
|---|---|
| `knee_angle_deg` | Interior hip–knee–ankle angle. A straight knee is 180°. |
| `hip_angle_deg` | Interior shoulder–hip–knee angle. |
| `torso_lean_deg` | Angle of the hip-to-shoulder vector from the upward image vertical. Upright is 0°. |
| `shin_lean_deg` | Angle of the ankle-to-knee vector from the upward image vertical. |
| `hip_depth_ratio` | Vertical hip position minus knee position, divided by projected leg length. Positive when the hip is lower on screen. |
| `knee_ankle_offset_ratio` | Absolute horizontal knee-to-ankle distance divided by projected leg length. |

Distances and angles are in the image plane. Use a level side view and consistent camera placement. The lean and horizontal-offset features discard left/right direction so they work when the person faces either way. Camera tilt and oblique views can change the measurements. The development clip has an oblique side view and a squat machine.

The default requires four finite points on one side, visibility of at least 0.5 for each point, positions inside the frame, and projected segment lengths of at least one pixel. If both sides pass, use the side with the higher minimum visibility (left wins a tie). The threshold is configurable and should be reviewed on the team's recordings. Use `--side left` or `--side right` to fix the side for a known camera position. Keep poor-technique examples that pass these measurement checks.

For an offline before-and-after example, run:

```powershell
python -m preprocessing.prepare_dataset preprocessing/example/landmarks.jsonl --out output/geometry_check
```

The fixture includes an upright leg, a bent knee, the same bent pose shifted and scaled, an occluded knee and an undetected pose. Compare frame IDs in the two output CSVs with the raw JSONL.

## Numerical validation

Run `python -m preprocessing.test_audit` from the repository root. The audit also works offline. The verified run used CPython 3.14.5 and OpenCV 5.1.0 for the optional marker-video test. The demo dependencies pinned above were not installed in that environment.

The audit generates 12,000 planar poses across five frame sizes (square, landscape and portrait), starting from known segment lengths and orientations. It derives the six expected measurements directly from those parameters before generating image landmarks. Across 72,000 comparisons, the greatest angular difference was 5.68 × 10⁻¹³ degrees and the greatest ratio difference was 2.91 × 10⁻¹⁵ on the verification machine. These numbers measure floating-point agreement for supplied coordinates.

The second fixture frame (index 1) has pixel coordinates shoulder (85, 68), hip (105, 140), knee (165, 120) and ankle (185, 180). The two knee vectors are perpendicular. Both leg segments have length √4000 pixels. Both ratio numerators are 20 pixels. An independent triangle calculation gives:

| Feature | Reference value (rounded for display) |
|---|---:|
| Knee angle | 90.000000° |
| Hip angle | 87.089162° |
| Torso lean | 15.524111° |
| Shin lean | 18.434949° |
| Hip depth / projected leg length | 0.158114 |
| Knee–ankle horizontal offset / projected leg length | 0.158114 |

The same fixture retains all six values when translated, uniformly scaled or reflected horizontally. CSV numbers now round-trip to the original Python floats. The tests cover side selection, landmark indices, missing points, invalid values, image bounds, the visibility cutoff, duplicate frame IDs, the one-pixel segment boundary and timestamp provenance. An actual encoded video with color markers exercises decoding, RGB conversion, coordinates, timing and CSV export using a marker reader as a stand-in for the pose estimator.

**Camera accuracy remains unmeasured.** In a controlled orthographic simulation, turning the example movement plane 45° away from the camera changes the apparent 90° knee to 78.02°. This is one pose, not a general correction factor. The visibility cutoff indicates whether MediaPipe can see a joint; it does not bound the angle error. A one-pixel limb passes the mathematical minimum but cannot support a precise human measurement. If automatic side selection changes during a repetition, inspect the recorded `side` or select one side explicitly.

For a real-camera accuracy figure, compare a set of held-out team frames with independent manually marked image joints at standing, lowering and bottom positions. Record the mean and maximum absolute angular errors and the proportion of rejected frames. This measures agreement on 2D images. Assessing true 3D angles requires an independent 3D reference. The public workout clip had no reference joint measurements and the full MediaPipe run was unavailable during this audit.

## Integration

```python
from preprocessing.feature_engineering import FEATURES_BY_EXERCISE, UnusableFrame, extract_features, named_landmarks

# points is the list of MediaPipe image landmarks for one person.
try:
    # Use the exercise and working side chosen by the user.
    side, visibility, features = extract_features(named_landmarks(points), width, height,
                                                 exercise=exercise, side=working_side)
except UnusableFrame:
    message = "Move into view"
else:
    model_input = [[features[name] for name in FEATURES_BY_EXERCISE[exercise]]]
    # Apply the team's fitted preprocessing and trained classifier to model_input.
```

Use the team's reviewed `label` as the target. Keep IDs and visibility for auditing. `FEATURE_COLUMNS` is the original six-column squat alias. The audit also checks 4,000 generated curl poses against independently chosen segment orientations and lengths. On one-arm fixtures it checks the selected arm, visibility rejection and the CSV result. Split tests check complete row preservation, non-overlap of participants and videos, repeatability and invalid input.

## Reused material

The demo downloads **Squat – exercise demonstration video**, by FitnessScape, derived from *Half Rack Workout*, from Wikimedia Commons. The source clip is unmodified. It is a development example with no team technique labels. [Source and original download](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

The video adapter uses Google's pretrained MediaPipe Pose model for landmarks and OpenCV for decoding. The team's posture classifier is a separate component. This starter implementation and its documentation were prepared with OpenAI Codex assistance. The bundled example coordinates are synthetic.
