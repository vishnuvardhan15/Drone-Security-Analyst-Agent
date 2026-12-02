"""Real-video mechanics (with a stand-in captioner) and scalability."""

from datetime import datetime

import numpy as np
import pytest

from dsa.benchmark import run_benchmark
from dsa.indexing import FrameQuery
from dsa.perception.video import KeyframeStats, extract_keyframes, video_to_packets
from dsa.perception.vlm import VLMFrameAnalyzer

from .conftest import ROOT


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    import importlib.util

    spec = importlib.util.spec_from_file_location("mkvid", ROOT / "scripts" / "make_sample_video.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_video(tmp_path_factory.mktemp("vid") / "synthetic.mp4", seconds=20, fps=10)


def test_keyframes_skip_static_footage(video):
    stats = KeyframeStats()
    kfs = list(extract_keyframes(video, sample_fps=1.0, stats=stats, max_gap_s=30))
    times = [k.t_sec for k in kfs]
    assert stats.sampled == 20
    assert times[0] == 0.0  # first frame always kept
    assert not any(1.0 <= t <= 5.0 for t in times)  # static scene before the vehicle appears is skipped
    assert any(6.0 <= t <= 11.0 for t in times)  # vehicle crossing is kept
    assert any(14.0 <= t <= 18.0 for t in times)  # person walking is kept
    assert stats.reduction > 0.2


def test_heartbeat_keyframes(video):
    kfs = list(extract_keyframes(video, sample_fps=1.0, motion_threshold=1.1, max_gap_s=5))  # motion never enough
    assert [k.t_sec for k in kfs] == [0.0, 5.0, 10.0, 15.0]


class StandInCaptioner:
    """Deterministic captioner standing in for BLIP (weights cannot be downloaded in CI)."""

    def caption(self, image):
        # crude colour heuristic just to vary the caption by content
        blue = (image[215:275, :, 0] > 160).mean() > 0.05
        return "a blue pickup truck driving on the road" if blue else "an empty road next to a gate"


def test_video_to_index_end_to_end(video, pipeline, tmp_path):
    packets = video_to_packets(video, StandInCaptioner().caption, pipeline.map, datetime(2026, 12, 1, 23, 0),
                               zone="main_gate", out_dir=tmp_path / "kf", sample_fps=1.0)
    assert packets and all(p.frame.image_path and p.frame.source.startswith("video:") for p in packets)
    assert (tmp_path / "kf").exists() and len(list((tmp_path / "kf").glob("*.jpg"))) == len(packets)
    pipeline.run(packets)
    trucks = pipeline.index.query_frames(FrameQuery(object_type="truck"))
    assert trucks, "captioned truck frames must be indexed and queryable"
    alerts = [a["rule_id"] for a in pipeline.index.alerts()]
    assert "unknown_vehicle_night" in alerts  # 23:00 + unknown truck -> alert, same rules as simulated frames


def test_vlm_analyzer_captions_image_frames(pipeline, tmp_path):
    import cv2

    from dsa.models import Frame

    img = np.zeros((360, 640, 3), np.uint8)
    img[215:275, :, 0] = 200
    path = tmp_path / "f.jpg"
    cv2.imwrite(str(path), img)
    vlm = VLMFrameAnalyzer(StandInCaptioner(), pipeline.analyzer)
    dets = vlm.analyze(Frame(frame_id=1, ts=datetime(2026, 12, 1), description="pending", image_path=str(path)),
                       "garage")
    assert dets[0].object_type == "truck" and dets[0].color == "blue" and dets[0].zone == "garage"


def test_scalability_benchmark(tmp_path):
    report = run_benchmark(n_frames=3000, days=2, seed=3, db_dir=str(tmp_path))
    assert report["pipeline"]["frames"] == 3000
    assert report["index"]["frames"] == 3000
    assert report["pipeline"]["frames_per_s"] > 200  # far above a 1 fps analysed-frame rate
    assert report["query_latency_ms_median"]["structured: all truck frames"] < 500
