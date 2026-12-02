"""Generate a small synthetic test video (no download needed).

It shows a static "driveway" for a few seconds, then a vehicle-like block
driving across, then a person-like figure walking in. It exists to test
the *video mechanics* (decoding, motion-based keyframe selection, frame
timestamps, keyframe images) end-to-end. It is not meant to be captioned
meaningfully by a VLM - use real footage for that (see README, "Real video").

Usage:  python scripts/make_sample_video.py --out data/videos/synthetic_gate.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def make_video(out: Path, seconds: int = 20, fps: int = 10, size: tuple[int, int] = (640, 360)) -> Path:
    w, h = size
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open a video writer (mp4v codec missing?)")
    base = np.full((h, w, 3), (70, 90, 70), np.uint8)  # grass
    cv2.rectangle(base, (0, 200), (w, 290), (90, 90, 90), -1)  # road
    cv2.rectangle(base, (260, 40), (380, 200), (60, 60, 140), -1)  # gate house
    rng = np.random.default_rng(0)
    for i in range(seconds * fps):
        t = i / fps
        frame = base.copy()
        if 5 <= t < 12:  # vehicle crossing
            x = int((t - 5) / 7 * (w + 160)) - 160
            cv2.rectangle(frame, (x, 215), (x + 150, 275), (200, 120, 40), -1)  # blue pickup body (BGR)
            cv2.rectangle(frame, (x + 95, 195), (x + 145, 225), (230, 230, 230), -1)  # cab
        if 14 <= t < 19:  # person walking in
            x = int(100 + (t - 14) * 40)
            cv2.circle(frame, (x, 175), 10, (40, 40, 40), -1)
            cv2.rectangle(frame, (x - 8, 185), (x + 8, 230), (20, 20, 20), -1)
        noise = rng.integers(0, 4, frame.shape, dtype=np.uint8)  # sensor noise below the motion threshold
        writer.write(cv2.add(frame, noise))
    writer.release()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/videos/synthetic_gate.mp4")
    ap.add_argument("--seconds", type=int, default=20)
    args = ap.parse_args()
    print(f"wrote {make_video(Path(args.out), seconds=args.seconds)}")
