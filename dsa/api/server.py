"""REST API + live dashboard (FastAPI).

Start with `python -m dsa serve` and open http://127.0.0.1:8000 .
Interactive API docs are served at /docs (OpenAPI).

Endpoints
---------
GET  /api/health                     liveness + agent backend
GET  /api/stream?scenario=&speed=    replay a scenario in real time (Server-Sent Events)
POST /api/run                        process a scenario instantly
POST /api/ingest                     push ONE live frame (+ optional telemetry)
GET  /api/frames                     structured frame query
GET  /api/search?q=&mode=            keyword / semantic / hybrid search
GET  /api/alerts | /api/entities | /api/telemetry | /api/stats
GET  /api/summary?detailed=          one-sentence or detailed summary
GET  /api/recommendations            prioritised actions
POST /api/ask                        question to the analyst agent (session-aware)
GET  /api/context?q=                 the exact context the LLM agent would receive
GET  /api/rules, POST /api/rules/suggest
GET  /api/property                   zones + geofence for the dashboard map
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..agent.tools import AnalystTools
from ..alerts import load_rules
from ..alerts.nl_rules import compile_rule
from ..config import PROJECT_ROOT, get_settings
from ..indexing import hybrid_search, semantic_search
from ..models import DroneMode, Frame, SensorPacket, Telemetry
from ..runtime import Runtime
from ..simulation import build_packets, load_scenario

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
SCENARIO_DIR = PROJECT_ROOT / "data" / "scenarios"

app = FastAPI(title="Drone Security Analyst Agent", version="1.0.0",
              description="Telemetry + video frame analysis, alerts, frame index and analyst agent.")

_state: dict = {}
_run_lock = threading.Lock()


def rt() -> Runtime:
    if "rt" not in _state:
        runtime = Runtime.create(get_settings())
        if runtime.pipeline.index.stats()["frames"] == 0:  # first start: load the demo day
            runtime.run_scenario(write_jsonl=False)
        _state["rt"] = runtime
    return _state["rt"]


def tools() -> AnalystTools:
    r = rt()
    return AnalystTools(r.pipeline.index, r.pipeline.map)


def _scenario_path(name: Optional[str]) -> Path:
    if not name:
        return rt().settings.scenario_path
    p = (SCENARIO_DIR / Path(name).name).resolve()  # only files inside data/scenarios
    if not p.is_file() or p.suffix not in (".json", ".txt"):
        raise HTTPException(404, f"scenario '{name}' not found in data/scenarios")
    return p


def _result_payload(r) -> dict:
    return {
        "frame": r.frame.model_dump(mode="json"),
        "telemetry": r.telemetry.model_dump(mode="json"),
        "detections": [dict(d.model_dump(mode="json"), label=d.label) for d in r.detections],
        "logs": [e.model_dump(mode="json") for e in r.logs],
        "alerts": [a.model_dump(mode="json") for a in r.alerts],
        "latency_ms": round(r.latency_ms, 3),
    }


# ------------------------------------------------------------------ models
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    session_id: str = Field(default="web", max_length=64, pattern=r"^[\w-]+$")


class RuleRequest(BaseModel):
    text: str = Field(min_length=3, max_length=300)


class TelemetryIn(BaseModel):
    lat: Optional[float] = None
    lon: Optional[float] = None
    altitude_m: float = Field(default=35.0, ge=-50, le=1000)
    battery_pct: float = Field(default=80.0, ge=0, le=100)
    mode: DroneMode = DroneMode.PATROL


class IngestRequest(BaseModel):
    description: str = Field(min_length=1, max_length=2000)
    ts: Optional[datetime] = None
    zone: Optional[str] = Field(default=None, max_length=64)
    telemetry: Optional[TelemetryIn] = None


class RunRequest(BaseModel):
    scenario: Optional[str] = None


# ---------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    r = rt()
    return {"status": "ok", "agent": r.backend, "analyzer": r.pipeline.analyzer.name,
            "frames": r.pipeline.index.stats()["frames"]}


@app.get("/api/scenarios")
def scenarios():
    return sorted(p.name for p in SCENARIO_DIR.glob("*") if p.suffix in (".json", ".txt"))


@app.post("/api/run")
def run(req: RunRequest):
    path = _scenario_path(req.scenario)
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "a scenario is already running")
    try:
        r = rt()
        r.reset()
        stats = r.run_scenario(path)
        return {"stats": stats.summary(), "summary": r.agent.summary()}
    finally:
        _run_lock.release()


@app.get("/api/stream")
async def stream(scenario: Optional[str] = None, speed: float = Query(600.0, gt=0, le=100_000),
                 max_delay: float = Query(1.5, ge=0, le=10)):
    """Replay a scenario as a live feed (Server-Sent Events, one event per frame)."""
    path = _scenario_path(scenario)
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "a scenario is already running")
    r = rt()
    r.reset()
    packets = build_packets(load_scenario(path), r.pipeline.map)

    async def events():
        try:
            prev = None
            for p in packets:
                if prev is not None:
                    gap = (p.frame.ts - prev).total_seconds() / speed
                    await asyncio.sleep(min(max(gap, 0.05), max_delay))
                prev = p.frame.ts
                res = r.pipeline.process(p)
                yield f"event: frame\ndata: {json.dumps(_result_payload(res))}\n\n"
            r.pipeline.finalize()
            r.agent.reset_sessions()
            yield f"event: done\ndata: {json.dumps({'summary': r.agent.summary()})}\n\n"
        finally:
            _run_lock.release()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/ingest")
def ingest(req: IngestRequest):
    """Push one live frame description (+ optional telemetry) through the pipeline."""
    r = rt()
    pm = r.pipeline.map
    zone = pm.normalise_zone(req.zone) if req.zone else None
    if req.zone and zone is None:
        raise HTTPException(422, f"unknown zone '{req.zone}'")
    ts = req.ts or datetime.now().replace(microsecond=0)
    tin = req.telemetry or TelemetryIn()
    lat, lon = tin.lat, tin.lon
    if lat is None or lon is None:
        lat, lon = pm.zone_center_latlon(zone) if zone in pm.zones else (pm.origin_lat, pm.origin_lon)
    with _run_lock:
        next_id = r.pipeline.index.max_frame_id() + 1
        packet = SensorPacket(
            frame=Frame(frame_id=next_id, ts=ts, description=req.description, zone_hint=pm.display(zone) if zone
                        else None, source="api"),
            telemetry=Telemetry(ts=ts, lat=lat, lon=lon, altitude_m=tin.altitude_m, battery_pct=tin.battery_pct,
                                mode=tin.mode),
        )
        res = r.pipeline.process(packet)
    return _result_payload(res)


@app.get("/api/frames")
def frames(object: Optional[str] = None, category: Optional[str] = None, color: Optional[str] = None,
           make: Optional[str] = None, model: Optional[str] = None, zone: Optional[str] = None,
           action: Optional[str] = None, entity: Optional[str] = None,
           time_from: Optional[str] = Query(None, alias="from"), time_to: Optional[str] = Query(None, alias="to"),
           text: Optional[str] = None, alerts_only: bool = False, limit: int = Query(100, ge=1, le=5000)):
    try:
        return tools().search_frames(object_type=object, category=category, color=color, make=make, model=model,
                                     zone=zone, action=action, entity_id=entity, time_from=time_from,
                                     time_to=time_to, text=text, only_alerts=alerts_only, limit=limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/search")
def search(q: str = Query(min_length=1, max_length=200),
           mode: str = Query("hybrid", pattern="^(hybrid|semantic|keyword)$"),
           limit: int = Query(10, ge=1, le=100)):
    idx = rt().pipeline.index
    if mode == "keyword":
        rows = idx.search_text(q, limit=limit, mode="or")
    elif mode == "semantic":
        rows = semantic_search(idx, q, limit=limit)
    else:
        rows = hybrid_search(idx, q, limit=limit)
    t = tools()
    return [t.frame_brief(f) for f in rows]


@app.get("/api/alerts")
def alerts(min_severity: Optional[str] = Query(None, pattern="^(info|low|medium|high|critical)$"),
           time_from: Optional[str] = Query(None, alias="from"), time_to: Optional[str] = Query(None, alias="to"),
           limit: int = Query(200, ge=1, le=5000)):
    try:
        return tools().list_alerts(min_severity=min_severity, time_from=time_from, time_to=time_to, limit=limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/entities")
def entities(category: Optional[str] = None):
    return tools().list_objects(category)


@app.get("/api/entities/{entity_id}")
def entity(entity_id: str):
    reports = tools().entity_report(entity_id)
    if not reports:
        raise HTTPException(404, "entity not found")
    return reports[0]


@app.get("/api/telemetry")
def telemetry(limit: int = Query(2000, ge=1, le=100_000)):
    return rt().pipeline.index.telemetry(limit=limit)


@app.get("/api/stats")
def stats():
    return rt().pipeline.index.stats()


@app.get("/api/summary")
def summary(detailed: bool = False):
    return {"summary": rt().agent.summary(detailed=detailed)}


@app.get("/api/recommendations")
def recommendations():
    return rt().agent.recommendations()


@app.post("/api/ask")
def ask(req: AskRequest):
    return rt().agent.ask(req.question, session_id=req.session_id).to_dict()


@app.get("/api/context")
def context(q: str = ""):
    return {"context": rt().agent.context_fn(q)}


@app.get("/api/rules")
def rules():
    return [r.model_dump(mode="json", exclude_none=True) for r in load_rules(rt().settings.rules_path)]


@app.post("/api/rules/suggest")
def suggest_rule(req: RuleRequest):
    r = rt()
    try:
        rule = compile_rule(req.text, r.pipeline.map, r.chat_model)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return rule.model_dump(mode="json", exclude_none=True)


@app.get("/api/property")
def property_map():
    pm = rt().pipeline.map
    return {
        "name": pm.name,
        "origin": {"lat": pm.origin_lat, "lon": pm.origin_lon},
        "geofence": pm.geofence,
        "zones": [{"id": z.zone_id, "display": z.display, "center": z.center, "radius_m": z.radius_m,
                   "restricted": z.restricted} for z in pm.zones.values()],
    }
