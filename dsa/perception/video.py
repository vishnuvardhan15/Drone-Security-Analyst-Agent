"""Real-video ingestion: keyframe sampling + captioning -> sensor packets.

Captioning every frame of a 30 fps stream is wasteful (and slow on CPU), and
most consecutive frames are near-identical. We therefore:

1. sample the video at `sample_fps` (default 1 frame/second),
2. compute a cheap motion score: the fraction of pixels (downscaled,
   blurred grayscale) that changed by more than `pixel_delta` compared with
   the last *kept* keyframe - robust to sensor noise and to small objects,
3. keep a frame only if the score is above `motion_threshold`, or if
   `max_gap_s` seconds passed without a keyframe (heartbeat), so a static
   threat (someone standing still) is still re-checked periodically.

Only keyframes are sent to the VLM. On typical surveillance footage this
cuts VLM calls by an order of magnitude; the saving is reported by
`KeyframeStats`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from ..models import DroneMode, Frame, SensorPacket, Telemetry
from ..property import PropertyMap


@dataclass
class Keyframe:
    index: int  # frame index in the source video
    t_sec: float
    image: object  # numpy BGR array
    motion: float


@dataclass
class KeyframeStats:
    total_frames: int = 0
    sampled: int = 0
    kept: int = 0
    fps: float = 0.0
    duration_s: float = 0.0
    motion_scores: list[float] = field(default_factory=list)

    @property
    def reduction(self) -> float:
        return 1.0 - (self.kept / self.sampled) if self.sampled else 0.0


def extract_keyframes(
    video_path: str | Path,
    sample_fps: float = 1.0,
    motion_threshold: float = 0.01,
    max_gap_s: float = 10.0,
    max_frames: Optional[int] = None,
    stats: Optional[KeyframeStats] = None,
    pixel_delta: float = 0.06,
) -> Iterator[Keyframe]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    stats = stats if stats is not None else KeyframeStats()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stats.fps, stats.total_frames = fps, total
    stats.duration_s = total / fps if fps else 0.0
    step = max(1, int(round(fps / sample_fps)))

    last_small = None
    last_kept_t = -1e9
    kept = 0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                stats.sampled += 1
                t = idx / fps
                small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
                small = small.astype(np.float32) / 255.0
                # motion = fraction of pixels that changed noticeably since the last keyframe
                motion = 1.0 if last_small is None else float(np.mean(np.abs(small - last_small) > pixel_delta))
                stats.motion_scores.append(round(motion, 4))
                if motion >= motion_threshold or (t - last_kept_t) >= max_gap_s:
                    last_small, last_kept_t = small, t
                    kept += 1
                    stats.kept = kept
                    yield Keyframe(index=idx, t_sec=round(t, 2), image=frame, motion=round(motion, 4))
                    if max_frames and kept >= max_frames:
                        break
            idx += 1
    finally:
        cap.release()


def video_to_packets(
    video_path: str | Path,
    describe: Callable[[object], str],
    property_map: PropertyMap,
    start_ts: datetime,
    zone: str = "main_gate",
    out_dir: Optional[str | Path] = None,
    first_frame_id: int = 1,
    stats: Optional[KeyframeStats] = None,
    **keyframe_kwargs,
) -> list[SensorPacket]:
    """Caption the keyframes of a video and wrap them as sensor packets.

    The drone is assumed to hover over `zone` while recording (telemetry is
    synthesised accordingly). Keyframe images are written to `out_dir` so the
    index can link every caption back to its image.
    """
    import cv2

    zone_id = property_map.normalise_zone(zone) or zone
    lat, lon = property_map.zone_center_latlon(zone_id) if zone_id in property_map.zones else (
        property_map.origin_lat, property_map.origin_lon)
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    packets: list[SensorPacket] = []
    for n, kf in enumerate(extract_keyframes(video_path, stats=stats, **keyframe_kwargs)):
        ts = start_ts + timedelta(seconds=kf.t_sec)
        image_path = None
        if out:
            image_path = str(out / f"frame_{kf.index:06d}.jpg")
            cv2.imwrite(image_path, kf.image)
        caption = describe(kf.image)
        packets.append(
            SensorPacket(
                frame=Frame(
                    frame_id=first_frame_id + n,
                    ts=ts,
                    description=caption or "empty scene",
                    zone_hint=property_map.display(zone_id),
                    source=f"video:{Path(video_path).name}@{kf.t_sec:.1f}s",
                    image_path=image_path,
                ),
                telemetry=Telemetry(
                    ts=ts, lat=lat, lon=lon, altitude_m=30.0, battery_pct=90.0, mode=DroneMode.HOVER
                ),
            )
        )
    return packets
