"""The real-time processing pipeline.

For every sensor packet (one frame + its telemetry):

    telemetry --> zone / geofence resolution --> telemetry rules ----------+
    frame ------> FrameAnalyzer (text | LLM | VLM caption) --> detections  |
                  --> EntityTracker (re-ID, entries, dwell) ----------------+--> AlertEngine
                  --> contextual log lines                                  |
    everything --> FrameIndex (SQLite/FTS5)  +  ContextManager  +  sinks <--+

Sinks are plain callables (console printer, JSONL writer, server-sent
events queue for the dashboard), so new outputs - SMS, Slack, MQTT - can be
plugged in without touching the pipeline.
"""

from __future__ import annotations

import json
import logging
import statistics
import time as _time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .alerts import AlertEngine, Observation, format_duration, load_rules
from .config import Settings, get_settings
from .context import ContextManager
from .indexing import FrameIndex
from .models import Detection, LogEvent, PipelineResult, SensorPacket
from .perception import FrameAnalyzer, build_analyzer
from .property import PropertyMap
from .tracking import EntityTracker, TrackUpdate

log = logging.getLogger(__name__)

Sink = Callable[[PipelineResult], None]

_ACTION_PHRASE = {
    None: "spotted at", "enter": "entered at", "exit": "left via", "park": "parked at", "idle": "idling at",
    "stand": "standing at", "loiter": "loitering at", "walk": "walking at", "run": "running at",
    "climb": "climbing at", "tamper": "tampering with an entrance at", "carry": "carrying an item at",
    "deliver": "delivered at", "drive": "driving at", "pass": "passing by", "peer": "looking in at",
    "work": "working at", "open": "opening", "inspect": "inspecting at", "rise": "rising at",
    "graze": "grazing at", "move": "moving at",
}


@dataclass
class RunStats:
    frames: int = 0
    detections: int = 0
    alerts: int = 0
    elapsed_s: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.elapsed_s if self.elapsed_s else 0.0

    def summary(self) -> dict:
        lat = sorted(self.latencies_ms) or [0.0]
        return {
            "frames": self.frames,
            "detections": self.detections,
            "alerts": self.alerts,
            "elapsed_s": round(self.elapsed_s, 3),
            "frames_per_s": round(self.fps, 1),
            "latency_ms_mean": round(statistics.fmean(lat), 3),
            "latency_ms_p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 3),
        }


class SecurityPipeline:
    def __init__(self, settings: Settings, property_map: PropertyMap, analyzer: FrameAnalyzer,
                 engine: AlertEngine, index: FrameIndex, tracker: Optional[EntityTracker] = None,
                 context: Optional[ContextManager] = None, autocommit: bool = True):
        self.settings = settings
        self.map = property_map
        self.analyzer = analyzer
        self.engine = engine
        self.index = index
        self.tracker = tracker or EntityTracker(
            visit_gap=timedelta(minutes=settings.visit_gap_minutes),
            dwell_gap=timedelta(seconds=settings.dwell_gap_seconds),
        )
        self.context = context or ContextManager(property_map, max_chars=settings.context_max_chars)
        self.autocommit = autocommit
        self.sinks: list[Sink] = []
        self._dirty_entities: set[str] = set()

    # ------------------------------------------------------------ factory
    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None, reset: bool = True, chat_model=None,
                      autocommit: bool = True) -> SecurityPipeline:
        settings = settings or get_settings()
        settings.ensure_dirs()
        property_map = PropertyMap.load(settings.property_path)
        rules = load_rules(settings.rules_path)
        index = FrameIndex(settings.db_path)
        if reset:
            index.clear()
        analyzer = build_analyzer(settings, property_map, chat_model)
        return cls(settings, property_map, analyzer, AlertEngine(rules, property_map), index, autocommit=autocommit)

    def add_sink(self, sink: Sink) -> None:
        self.sinks.append(sink)

    # ------------------------------------------------------------ process
    def process(self, packet: SensorPacket) -> PipelineResult:
        t0 = _time.perf_counter()
        frame = packet.frame
        tel = packet.telemetry.model_copy(update={
            "zone": self.map.resolve_zone(packet.telemetry.lat, packet.telemetry.lon),
            "inside_geofence": self.map.inside_geofence(packet.telemetry.lat, packet.telemetry.lon),
        })
        logs: list[LogEvent] = []
        alerts = self.engine.evaluate_telemetry(tel, frame.frame_id)

        detections = self.analyzer.analyze(frame, tel.zone)
        for det in detections:
            upd = self.tracker.update(det, frame.ts, frame.frame_id)
            self._dirty_entities.add(upd.entity.entity_id)
            logs.append(self._log_line(det, upd, frame.ts, frame.frame_id))
            alerts.extend(self.engine.evaluate_detection(Observation(det, upd, frame.ts, frame.frame_id)))

        for a in alerts:
            logs.append(LogEvent(ts=a.ts, kind="alert", message=f"ALERT [{a.severity.value.upper()}] {a.message}",
                                 frame_id=a.frame_id, entity_id=a.entity_id, zone=a.zone))

        result = PipelineResult(frame=frame, telemetry=tel, detections=detections, logs=logs, alerts=alerts,
                                latency_ms=0.0)
        self.index.add_result(result, commit=self.autocommit)
        if self.autocommit:
            self.flush_entities()
        self.context.observe(result)
        result.latency_ms = (_time.perf_counter() - t0) * 1000
        for sink in self.sinks:
            try:
                sink(result)
            except Exception:  # noqa: BLE001 - a broken sink must not stop the pipeline
                log.exception("sink failed")
        return result

    def run(self, packets: Iterable[SensorPacket], realtime: bool = False, speed: float = 60.0,
            max_delay_s: float = 2.0, on_result: Optional[Sink] = None) -> RunStats:
        """Process a stream of packets.

        With `realtime=True` the gaps between frame timestamps are replayed,
        accelerated by `speed` (60 = one simulated minute per second) and
        capped at `max_delay_s` so long idle periods do not stall a demo.
        """
        stats = RunStats()
        start = _time.perf_counter()
        prev_ts: Optional[datetime] = None
        for packet in packets:
            if realtime and prev_ts is not None:
                gap = (packet.frame.ts - prev_ts).total_seconds() / max(speed, 1e-6)
                if gap > 0:
                    _time.sleep(min(gap, max_delay_s))
            prev_ts = packet.frame.ts
            r = self.process(packet)
            stats.frames += 1
            stats.detections += len(r.detections)
            stats.alerts += len(r.alerts)
            stats.latencies_ms.append(r.latency_ms)
            if on_result:
                on_result(r)
        self.finalize()
        stats.elapsed_s = _time.perf_counter() - start
        return stats

    def finalize(self) -> None:
        self.flush_entities()
        self.index.commit()

    def flush_entities(self) -> None:
        if not self._dirty_entities:
            return
        ents = [self.tracker.get(eid).to_dict() for eid in self._dirty_entities if self.tracker.get(eid)]
        self.index.upsert_entities(ents)
        self._dirty_entities.clear()

    # ------------------------------------------------------------ helpers
    def _log_line(self, det: Detection, upd: TrackUpdate, ts: datetime, frame_id: int) -> LogEvent:
        label = upd.entity.label or det.label
        phrase = _ACTION_PHRASE.get(det.action, f"{det.action} at")
        zone = self.map.display(det.zone)
        extras = []
        if upd.entry_counted:
            extras.append(f"entry #{upd.entries_today} today")
        if upd.dwell_seconds >= 60:
            extras.append(f"present {format_duration(upd.dwell_seconds)}")
        if upd.is_new_entity:
            extras.append("first sighting")
        msg = f"{label} {phrase} {zone}, {ts:%H:%M}."
        if extras:
            msg = msg[:-1] + f" ({', '.join(extras)})."
        kind = "entry" if upd.entry_counted else "exit" if upd.exit_counted else "detection"
        return LogEvent(ts=ts, kind=kind, message=msg, frame_id=frame_id, entity_id=upd.entity.entity_id,
                        zone=det.zone, object_type=det.object_type)


# ---------------------------------------------------------------- sinks
class JsonlSink:
    """Append every log line and alert to a JSON-lines file (audit trail)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")

    def __call__(self, r: PipelineResult) -> None:
        for e in r.logs:
            self._fh.write(json.dumps({"type": "log", **e.model_dump(mode="json")}) + "\n")
        for a in r.alerts:
            self._fh.write(json.dumps({"type": "alert", **a.model_dump(mode="json")}) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
