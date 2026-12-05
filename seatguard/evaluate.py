"""Compare the three course-project variants on labeled webcam clips."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2

from .profile import load_profile
from .trials import Comparison, LABELS, VARIANTS
from .vision import Vision


def clip_rows(engine, path, label):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"Unknown frame rate for {path}")
    spacing = max(1, math.ceil(fps / 8))
    comparison = Comparison(started=0, fixed_challenge=True)
    frames = 0
    samples = 0
    try:
        while capture.grab():
            frame_index = frames
            frames += 1
            if frame_index % spacing:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            samples += 1
            timestamp = frame_index / fps
            snapshot = engine.inspect(frame)
            comparison.observe(timestamp, snapshot.observation, snapshot.similarity)
    finally:
        capture.release()
    if not samples:
        raise ValueError(f"No readable frames in {path}")
    return [
        dict(clip=path.name, label=label, variant=variant, accepted=result.first_unlock_s is not None,
             first_unlock_s=None if result.first_unlock_s is None else round(result.first_unlock_s, 3), sampled_frames=samples)
        for variant, result in zip(VARIANTS, comparison.results)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON list of objects with file and label")
    parser.add_argument("--output", type=Path, default=Path("evaluation.csv"))
    args = parser.parse_args()
    profile = load_profile()
    if profile is None:
        parser.error("Enroll an owner before evaluating recorded clips.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        parser.error("The list of labeled clips is empty.")
    engine = Vision()
    rows = []
    for entry in manifest:
        if entry.get("label") not in LABELS or not isinstance(entry.get("file"), str):
            parser.error(f"Use a file path and one of these labels: {', '.join(LABELS)}")
        engine.set_profile(profile)
        rows.extend(clip_rows(engine, args.manifest.parent / entry["file"], entry["label"]))
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for variant in VARIANTS:
        group = [row for row in rows if row["variant"] == variant]
        counts = []
        for label in LABELS:
            cases = [row for row in group if row["label"] == label]
            count = sum(row["accepted"] for row in cases)
            counts.append(f"{label} {count}/{len(cases)} accepted")
        print(f"{variant} — {', '.join(counts)}")
    print(f"Per-clip results saved to {args.output}")


if __name__ == "__main__":
    main()
