"""Read one or more landmark JSONL files, keeping source IDs and annotation granularity."""

import argparse
import csv
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .feature_engineering import FEATURES_BY_EXERCISE, UnusableFrame, extract_features
from .output_files import publish_outputs


META = ("video_id", "subject_id", "frame", "time_ms", "label")


def prepare(inputs, out, side="auto", min_visibility=0.5, exercise="squat"):
    columns = FEATURES_BY_EXERCISE[exercise]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts, seen = Counter(), set()
    with TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        with ExitStack() as stack:
            def table(name, fields):
                f = stack.enter_context((tmp / name).open("w", newline="", encoding="utf-8"))
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                return writer
            kept = table("features.csv", (*META, "side", "min_visibility", *columns, "time_source", "exercise"))
            rejected = table("rejected_frames.csv", (*META, "reason", "time_source", "exercise"))
            for path in inputs:
                with Path(path).open(encoding="utf-8-sig") as source:
                    for line_no, line in enumerate(source, 1):
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                            if row.get("exercise", exercise) != exercise:
                                raise ValueError(f"expected exercise {exercise}, got {row['exercise']}")
                            key = (row["video_id"], row["frame"])
                            if not isinstance(key[0], str) or not key[0].strip() or type(key[1]) is not int or key[1] < 0:
                                raise ValueError("expected nonempty video_id and nonnegative integer frame")
                            # Use the same recording identity as the train/test splitter.
                            key = key[0].strip(), key[1]
                            if key in seen:
                                raise ValueError(f"duplicate video_id/frame {key}")
                            seen.add(key)
                            meta = {k: row.get(k, "") for k in META}
                            meta["exercise"] = exercise
                            meta["time_source"] = row.get("time_source", "input" if meta["time_ms"] not in (None, "") else "")
                            selected, visibility, values = extract_features(
                                row["landmarks"], row["width"], row["height"],
                                side=side if side != "auto" else row.get("active_side", "auto"),
                                min_visibility=min_visibility, exercise=exercise)
                        except UnusableFrame as exc:
                            counts["rejected"] += 1
                            rejected.writerow({**meta, "reason": str(exc)})
                            continue
                        except (ValueError, KeyError, TypeError, AttributeError) as exc:
                            raise ValueError(f"{path}, line {line_no}: {exc}") from exc
                        kept.writerow({**meta, "side": selected, "min_visibility": visibility, **values})
                        counts["kept"] += 1
        if not seen:
            raise ValueError("No input frames. Check the landmark JSONL files.")
        publish_outputs(tmp, out, ("features.csv", "rejected_frames.csv"))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--side", choices=("auto", "left", "right"), default="auto")
    parser.add_argument("--exercise", choices=FEATURES_BY_EXERCISE, default="squat")
    parser.add_argument("--min-visibility", type=float, default=0.5)
    args = parser.parse_args()
    try:
        counts = prepare(args.inputs, args.out, args.side, args.min_visibility, args.exercise)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(f"Kept {counts['kept']}, rejected {counts['rejected']}. Output: {args.out.resolve()}")
    raise SystemExit(0 if counts["kept"] else 1)
