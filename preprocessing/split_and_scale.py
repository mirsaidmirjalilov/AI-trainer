"""Split frame-level feature CSVs without putting frames of a recording on both sides."""

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .output_files import publish_outputs


def split_dataset(inputs, out, test_size=0.2, seed=42, group_by="auto"):
    """Split whole people (or whole videos) and preserve every input row and column."""
    if not 0 < test_size < 1 or group_by not in ("auto", "subject_id", "video_id"):
        raise ValueError("Use 0 < test_size < 1 and group_by auto, subject_id or video_id.")
    out = Path(out)
    targets = [(out / name).resolve() for name in ("train.csv", "test.csv")]
    fields, rows, seen = [], [], set()
    subjects = defaultdict(set)
    for path in map(Path, inputs):
        if path.resolve() in targets:
            raise ValueError("Choose an output directory separate from the input CSVs.")
        with path.open(encoding="utf-8-sig", newline="") as src:
            reader = csv.DictReader(src)
            header = reader.fieldnames or []
            if not {"video_id", "frame"} <= set(header) or len(header) != len(set(header)):
                raise ValueError(f"{path}: expected unique columns including video_id and frame")
            fields.extend(k for k in header if k not in fields)
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: row length differs from header")
                video, frame = row["video_id"].strip(), row["frame"].strip()
                if not video or not frame.isascii() or not frame.isdigit():
                    raise ValueError(f"{path}:{reader.line_num}: invalid recording ID or frame")
                key = video, int(frame)
                if key in seen:
                    raise ValueError(f"Duplicate recording/frame {key}; video IDs must be unique across inputs.")
                seen.add(key)
                subject = row.get("subject_id", "").strip()
                if subject:
                    subjects[video].add(subject)
                else:
                    subjects.setdefault(video, set())
                rows.append((video, row))
    if not rows:
        raise ValueError("No data rows to split.")
    if any(len(s) > 1 for s in subjects.values()):
        raise ValueError("One video maps to multiple subject IDs. Check recording IDs.")
    use_subjects = group_by == "subject_id" or (group_by == "auto" and any(subjects.values()))
    if use_subjects and not all(subjects.values()):
        raise ValueError("Some videos lack a subject ID. Fill the IDs or explicitly use --group-by video_id.")
    group_column = "subject_id" if use_subjects else "video_id"
    groups = {video: next(iter(s)) if use_subjects else video for video, s in subjects.items()}
    keys = sorted(set(groups.values()))
    if len(keys) < 2:
        raise ValueError(f"Need at least two distinct {group_column} groups to create train and test.")
    # The ratio applies to independent groups. Frame counts can differ across groups.
    n_test = min(len(keys)-1, max(1, math.floor(len(keys)*test_size + .5)))
    test_groups = set(random.Random(seed).sample(keys, n_test))
    parts = {"train": [], "test": []}
    for video, row in rows:
        parts["test" if groups[video] in test_groups else "train"].append(row)

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        folder = Path(staging)
        for part, records in parts.items():
            with (folder / (part+".csv")).open("w", encoding="utf-8", newline="") as dest:
                writer = csv.DictWriter(dest, fields)
                writer.writeheader()
                writer.writerows(records)
        publish_outputs(folder, out, ("train.csv", "test.csv"))
    counts = {part: len(items) for part, items in parts.items()}
    print(f"Grouped by {group_column}; seed={seed}; train: {len(keys)-n_test} groups, "
          f"{counts['train']} rows; test: {n_test} groups, {counts['test']} rows.")
    if "label" in fields:
        for part, items in parts.items():
            labels = Counter(row.get("label","").strip() or "(unlabeled)" for row in items)
            print(f"{part} labels: {dict(sorted(labels.items()))}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-by", choices=("auto","subject_id","video_id"), default="auto")
    args = parser.parse_args()
    try:
        split_dataset(args.inputs, args.out, args.test_size, args.seed, args.group_by)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Split failed: {error}\n")
