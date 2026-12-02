"""Scalability benchmark.

Generates N frames of patrol footage over D days, streams them through the
full pipeline into an on-disk SQLite index, then measures query latency for
the operations the agent relies on. Used by `dsa benchmark` and the tests.
"""

from __future__ import annotations

import statistics
import tempfile
import time
from datetime import date
from datetime import time as dtime
from pathlib import Path

from .agent import SecurityAnalystAgent
from .config import get_settings
from .indexing import FrameQuery, hybrid_search, semantic_search
from .pipeline import SecurityPipeline
from .simulation import build_packets, generate_scenario


def _timed(fn, repeat: int = 5) -> tuple[float, object]:
    durations, result = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        durations.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(durations), 2), result


def run_benchmark(n_frames: int = 20_000, days: int = 7, seed: int = 42, db_dir: str | None = None) -> dict:
    tmp = tempfile.TemporaryDirectory() if db_dir is None else None
    base = Path(db_dir or tmp.name)
    db_path = base / "benchmark.db"
    settings = get_settings(db_path=str(db_path), log_dir=str(base / "logs"))
    pipeline = SecurityPipeline.from_settings(settings, reset=True, autocommit=False)

    t0 = time.perf_counter()
    scenario = generate_scenario(n_frames=n_frames, days=days, start=date(2026, 12, 1), seed=seed)
    packets = build_packets(scenario, pipeline.map)
    gen_s = time.perf_counter() - t0

    stats = pipeline.run(packets)
    idx = pipeline.index
    agent = SecurityAnalystAgent(idx, pipeline.map)

    q_struct, r1 = _timed(lambda: idx.query_frames(FrameQuery(object_type="truck", limit=1000)))
    q_night, r2 = _timed(lambda: idx.query_frames(FrameQuery(category="person", tod_window=(dtime(22), dtime(5)),
                                                             limit=1000)))
    q_fts, r3 = _timed(lambda: idx.search_text("red jacket fence", limit=20, mode="and"))
    t_build = time.perf_counter()
    semantic_search(idx, "person climbing fence", limit=10)  # first call builds the TF-IDF index
    sem_build_ms = round((time.perf_counter() - t_build) * 1000, 1)
    q_sem, _ = _timed(lambda: semantic_search(idx, "someone near the warehouse at night", limit=10))
    q_hyb, _ = _timed(lambda: hybrid_search(idx, "smoke at the warehouse", limit=10))
    q_alerts, r4 = _timed(lambda: idx.alerts(min_severity="high"))
    q_agent, _ = _timed(lambda: agent.ask("How many times did the red Ford F150 enter?"), repeat=3)
    q_summary, _ = _timed(lambda: agent.summary(), repeat=3)

    report = {
        "frames": stats.frames,
        "days": days,
        "scenario_generation_s": round(gen_s, 2),
        "pipeline": stats.summary(),
        "index": {k: v for k, v in idx.stats().items() if k in ("frames", "detections", "entities", "alerts")},
        "db_size_mb": round(db_path.stat().st_size / 1e6, 2) if db_path.exists() else None,
        "tracked_entities_in_memory": len(pipeline.tracker.entities),
        "query_latency_ms_median": {
            "structured: all truck frames": q_struct,
            "structured: people at night (time-of-day wrap)": q_night,
            "fts5 keyword": q_fts,
            "semantic (tf-idf) query": q_sem,
            "semantic index build (one-off)": sem_build_ms,
            "hybrid (rrf)": q_hyb,
            "alerts >= high": q_alerts,
            "agent question (offline)": q_agent,
            "one-sentence summary": q_summary,
        },
        "result_sizes": {"truck_frames": len(r1), "night_person_frames": len(r2), "fts_hits": len(r3),
                         "high_alerts": len(r4)},
    }
    idx.close()
    if tmp:
        tmp.cleanup()
    return report
