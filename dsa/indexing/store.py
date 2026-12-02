"""Frame-by-frame index (SQLite + FTS5).

Why SQLite: zero setup, a single file the evaluator can open, ACID writes
from the live pipeline, B-tree indexes for structured filters (time, zone,
object, colour, entity) and the built-in FTS5 engine (BM25 ranking, porter
stemming) for keyword search over frame descriptions. For a single docked
drone this comfortably handles millions of frames; the same schema maps
1:1 to Postgres (+pgvector) when many drones report to a central server.

Tables
------
frames      one row per analysed frame (time, zone, description, GPS, battery)
detections  one row per object in a frame (type, colour, make, action, entity)
entities    one row per tracked entity (label, first/last seen, entries ...)
alerts      fired alerts with severity and evidence
logs        human-readable contextual log lines
telemetry   raw telemetry samples
frames_fts  FTS5 virtual table over description + labels + zone
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from typing import Any, Optional

from ..models import Alert, PipelineResult, Severity
from ..perception.lexicon import SEARCH_SYNONYMS

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id    INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,
    day         TEXT NOT NULL,
    tod         TEXT NOT NULL,
    zone        TEXT,
    description TEXT NOT NULL,
    labels      TEXT NOT NULL DEFAULT '',
    source      TEXT,
    image_path  TEXT,
    lat REAL, lon REAL, altitude_m REAL, battery_pct REAL,
    n_detections INTEGER NOT NULL DEFAULT 0,
    n_alerts     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_frames_ts   ON frames(ts);
CREATE INDEX IF NOT EXISTS ix_frames_tod  ON frames(tod);
CREATE INDEX IF NOT EXISTS ix_frames_zone ON frames(zone);

CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id    INTEGER NOT NULL REFERENCES frames(frame_id) ON DELETE CASCADE,
    ts          TEXT NOT NULL,
    tod         TEXT NOT NULL,
    object_type TEXT NOT NULL,
    category    TEXT NOT NULL,
    color TEXT, make TEXT, model TEXT,
    attributes  TEXT NOT NULL DEFAULT '[]',
    action      TEXT,
    zone        TEXT,
    count       INTEGER NOT NULL DEFAULT 1,
    confidence  REAL,
    entity_id   TEXT,
    label       TEXT
);
CREATE INDEX IF NOT EXISTS ix_det_frame  ON detections(frame_id);
CREATE INDEX IF NOT EXISTS ix_det_type   ON detections(object_type, ts);
CREATE INDEX IF NOT EXISTS ix_det_cat    ON detections(category, ts);
CREATE INDEX IF NOT EXISTS ix_det_entity ON detections(entity_id, ts);
CREATE INDEX IF NOT EXISTS ix_det_zone   ON detections(zone, ts);

CREATE TABLE IF NOT EXISTS entities (
    entity_id   TEXT PRIMARY KEY,
    label       TEXT,
    category    TEXT,
    object_type TEXT,
    color TEXT, make TEXT, model TEXT,
    first_seen  TEXT,
    last_seen   TEXT,
    sightings   INTEGER,
    visits      INTEGER,
    data        TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id      TEXT PRIMARY KEY,
    ts            TEXT NOT NULL,
    tod           TEXT NOT NULL,
    rule_id       TEXT NOT NULL,
    severity      TEXT NOT NULL,
    severity_rank INTEGER NOT NULL,
    message       TEXT NOT NULL,
    zone          TEXT,
    frame_id      INTEGER,
    entity_id     TEXT,
    evidence      TEXT
);
CREATE INDEX IF NOT EXISTS ix_alerts_ts ON alerts(ts);
CREATE INDEX IF NOT EXISTS ix_alerts_sev ON alerts(severity_rank, ts);

CREATE TABLE IF NOT EXISTS logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    message     TEXT NOT NULL,
    frame_id    INTEGER,
    entity_id   TEXT,
    zone        TEXT,
    object_type TEXT
);
CREATE INDEX IF NOT EXISTS ix_logs_ts ON logs(ts);

CREATE TABLE IF NOT EXISTS telemetry (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    frame_id    INTEGER,
    lat REAL, lon REAL, altitude_m REAL, heading_deg REAL, speed_mps REAL,
    battery_pct REAL, mode TEXT, zone TEXT, inside_geofence INTEGER
);
CREATE INDEX IF NOT EXISTS ix_tel_ts ON telemetry(ts);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    description, labels, zone, content='frames', content_rowid='frame_id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS frames_ai AFTER INSERT ON frames BEGIN
    INSERT INTO frames_fts(rowid, description, labels, zone)
    VALUES (new.frame_id, new.description, new.labels, new.zone);
END;
CREATE TRIGGER IF NOT EXISTS frames_ad AFTER DELETE ON frames BEGIN
    INSERT INTO frames_fts(frames_fts, rowid, description, labels, zone)
    VALUES ('delete', old.frame_id, old.description, old.labels, old.zone);
END;
"""


@dataclass
class FrameQuery:
    """Structured frame query. All filters are optional and combined with AND.

    Detection filters (object_type, category, color, make, model, action,
    entity_id, detection zone) must all hold for the *same* detection.
    """

    object_type: Optional[str] = None
    category: Optional[str] = None
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    action: Optional[str] = None
    entity_id: Optional[str] = None
    zone: Optional[str] = None
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    tod_window: Optional[tuple[time, time]] = None  # time-of-day, may wrap midnight
    text: Optional[str] = None  # FTS keywords
    has_alert: Optional[bool] = None
    limit: int = 100
    newest_first: bool = False


class FrameIndex:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.execute("PRAGMA synchronous = NORMAL")
        self.conn.executescript(SCHEMA)
        self._semantic = None  # lazily built TF-IDF index (see search.py)
        self._version = 0  # bumped on every write; invalidates the semantic cache

    # ------------------------------------------------------------ writes
    def add_result(self, r: PipelineResult, commit: bool = True) -> None:
        f, t = r.frame, r.telemetry
        labels = "; ".join(sorted({d.label for d in r.detections}))
        with self._lock:
            c = self.conn
            c.execute("DELETE FROM frames WHERE frame_id = ?", (f.frame_id,))
            c.execute("DELETE FROM detections WHERE frame_id = ?", (f.frame_id,))
            c.execute(
                "INSERT INTO frames(frame_id, ts, day, tod, zone, description, labels, source, image_path, lat, lon,"
                " altitude_m, battery_pct, n_detections, n_alerts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (f.frame_id, f.ts.isoformat(), f.ts.date().isoformat(), f.ts.strftime("%H:%M:%S"),
                 t.zone, f.description, labels, f.source, f.image_path, t.lat, t.lon, t.altitude_m,
                 t.battery_pct, len(r.detections), len(r.alerts)),
            )
            c.executemany(
                "INSERT INTO detections(frame_id, ts, tod, object_type, category, color, make, model, attributes,"
                " action, zone, count, confidence, entity_id, label) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(f.frame_id, f.ts.isoformat(), f.ts.strftime("%H:%M:%S"), d.object_type, d.category.value, d.color,
                  d.make, d.model, json.dumps(d.attributes), d.action, d.zone, d.count, d.confidence, d.entity_id,
                  d.label) for d in r.detections],
            )
            c.execute(
                "INSERT INTO telemetry(ts, frame_id, lat, lon, altitude_m, heading_deg, speed_mps, battery_pct, mode,"
                " zone, inside_geofence) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (t.ts.isoformat(), f.frame_id, t.lat, t.lon, t.altitude_m, t.heading_deg, t.speed_mps, t.battery_pct,
                 t.mode.value, t.zone, None if t.inside_geofence is None else int(t.inside_geofence)),
            )
            c.executemany(
                "INSERT INTO logs(ts, kind, message, frame_id, entity_id, zone, object_type) VALUES (?,?,?,?,?,?,?)",
                [(e.ts.isoformat(), e.kind, e.message, e.frame_id, e.entity_id, e.zone, e.object_type) for e in r.logs],
            )
            self._insert_alerts(r.alerts)
            self._version += 1
            if commit:
                c.commit()

    def _insert_alerts(self, alerts: Iterable[Alert]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO alerts(alert_id, ts, tod, rule_id, severity, severity_rank, message, zone,"
            " frame_id, entity_id, evidence) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(a.alert_id, a.ts.isoformat(), a.ts.strftime("%H:%M:%S"), a.rule_id, a.severity.value, a.severity.rank,
              a.message, a.zone, a.frame_id, a.entity_id, json.dumps(a.evidence, default=str)) for a in alerts],
        )

    def upsert_entities(self, entities: Iterable[dict]) -> None:
        with self._lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO entities(entity_id, label, category, object_type, color, make, model,"
                " first_seen, last_seen, sightings, visits, data) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(e["entity_id"], e["label"], e["category"], e["object_type"], e["color"], e["make"], e["model"],
                  e["first_seen"], e["last_seen"], e["sightings"], e["visits"], json.dumps(e)) for e in entities],
            )
            self.conn.commit()

    def commit(self) -> None:
        with self._lock:
            self.conn.commit()

    def clear(self) -> None:
        with self._lock:
            for table in ("detections", "frames", "entities", "alerts", "logs", "telemetry"):
                self.conn.execute(f"DELETE FROM {table}")  # noqa: S608 - fixed table names
            self.conn.execute("INSERT INTO frames_fts(frames_fts) VALUES ('rebuild')")
            self.conn.commit()
            self._version += 1

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------- reads
    def query_frames(self, q: FrameQuery) -> list[dict]:
        where, params = [], []
        det_where, det_params = [], []
        for col in ("object_type", "category", "color", "action", "entity_id"):
            val = getattr(q, col)
            if val:
                det_where.append(f"d.{col} = ?")
                det_params.append(val.lower() if col != "entity_id" else val)
        for col in ("make", "model"):
            val = getattr(q, col)
            if val:
                det_where.append(f"lower(replace(d.{col}, '-', '')) = ?")
                det_params.append(val.lower().replace("-", ""))
        if det_where:
            if q.zone:
                det_where.append("d.zone = ?")
                det_params.append(q.zone)
            where.append("EXISTS (SELECT 1 FROM detections d WHERE d.frame_id = f.frame_id AND "
                         + " AND ".join(det_where) + ")")
            params.extend(det_params)
        elif q.zone:
            where.append("(f.zone = ? OR EXISTS (SELECT 1 FROM detections d WHERE d.frame_id = f.frame_id"
                         " AND d.zone = ?))")
            params.extend([q.zone, q.zone])
        if q.start:
            where.append("f.ts >= ?")
            params.append(q.start.isoformat())
        if q.end:
            where.append("f.ts <= ?")
            params.append(q.end.isoformat())
        if q.tod_window:
            a, b = (t.strftime("%H:%M:%S") for t in q.tod_window)
            where.append("(f.tod >= ? AND f.tod <= ?)" if a <= b else "(f.tod >= ? OR f.tod <= ?)")
            params.extend([a, b])
        if q.text:
            fts = build_fts_query(q.text)
            if fts:
                where.append("f.frame_id IN (SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?)")
                params.append(fts)
        if q.has_alert is not None:
            where.append("f.n_alerts > 0" if q.has_alert else "f.n_alerts = 0")
        sql = "SELECT f.* FROM frames f"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += f" ORDER BY f.ts {'DESC' if q.newest_first else 'ASC'} LIMIT ?"
        params.append(max(1, min(int(q.limit), 10_000)))
        with self._lock:
            rows = [dict(r) for r in self.conn.execute(sql, params)]
        return self._attach_detections(rows)

    def search_text(self, text: str, limit: int = 20, mode: str = "and") -> list[dict]:
        """BM25-ranked keyword search with synonym expansion."""
        fts = build_fts_query(text, mode=mode)
        if not fts:
            return []
        with self._lock:
            rows = [dict(r) for r in self.conn.execute(
                "SELECT f.*, bm25(frames_fts) AS score FROM frames_fts JOIN frames f ON f.frame_id = frames_fts.rowid"
                " WHERE frames_fts MATCH ? ORDER BY score LIMIT ?", (fts, limit))]
        return self._attach_detections(rows)

    def get_frames(self, frame_ids: list[int]) -> list[dict]:
        if not frame_ids:
            return []
        marks = ",".join("?" * len(frame_ids))
        with self._lock:
            rows = {r["frame_id"]: dict(r) for r in self.conn.execute(
                f"SELECT * FROM frames WHERE frame_id IN ({marks})", frame_ids)}  # noqa: S608
        return self._attach_detections([rows[i] for i in frame_ids if i in rows])

    def max_frame_id(self) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT coalesce(max(frame_id), 0) FROM frames").fetchone()[0])

    def all_frames_text(self) -> list[tuple[int, str]]:
        with self._lock:
            return [(r[0], r[1]) for r in self.conn.execute(
                "SELECT frame_id, description || ' ' || labels || ' ' || coalesce(zone, '') FROM frames"
                " ORDER BY frame_id")]

    def alerts(self, min_severity: str | Severity | None = None, start: Optional[datetime] = None,
               end: Optional[datetime] = None, tod_window: Optional[tuple[time, time]] = None,
               rule_id: Optional[str] = None, limit: int = 500) -> list[dict]:
        where, params = [], []
        if min_severity:
            where.append("severity_rank >= ?")
            params.append(Severity.parse(min_severity).rank)
        if start:
            where.append("ts >= ?")
            params.append(start.isoformat())
        if end:
            where.append("ts <= ?")
            params.append(end.isoformat())
        if tod_window:
            a, b = (t.strftime("%H:%M:%S") for t in tod_window)
            where.append("(tod >= ? AND tod <= ?)" if a <= b else "(tod >= ? OR tod <= ?)")
            params.extend([a, b])
        if rule_id:
            where.append("rule_id = ?")
            params.append(rule_id)
        sql = "SELECT * FROM alerts" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = [dict(r) for r in self.conn.execute(sql, params)]
        for r in rows:
            r["evidence"] = json.loads(r["evidence"] or "{}")
        return rows

    def logs(self, start: Optional[datetime] = None, end: Optional[datetime] = None, kind: Optional[str] = None,
             limit: int = 1000, entity_id: Optional[str] = None,
             tod_window: Optional[tuple[time, time]] = None) -> list[dict]:
        where, params = [], []
        if entity_id:
            where.append("entity_id = ?")
            params.append(entity_id)
        if tod_window:
            a, b = (t.strftime("%H:%M:%S") for t in tod_window)
            where.append("(substr(ts, 12, 8) >= ? AND substr(ts, 12, 8) <= ?)" if a <= b
                         else "(substr(ts, 12, 8) >= ? OR substr(ts, 12, 8) <= ?)")
            params.extend([a, b])
        if start:
            where.append("ts >= ?")
            params.append(start.isoformat())
        if end:
            where.append("ts <= ?")
            params.append(end.isoformat())
        if kind:
            where.append("kind = ?")
            params.append(kind)
        sql = "SELECT * FROM logs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts, id LIMIT ?"
        params.append(limit)
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params)]

    def telemetry(self, start: Optional[datetime] = None, end: Optional[datetime] = None,
                  limit: int = 5000) -> list[dict]:
        where, params = [], []
        if start:
            where.append("ts >= ?")
            params.append(start.isoformat())
        if end:
            where.append("ts <= ?")
            params.append(end.isoformat())
        sql = "SELECT * FROM telemetry" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts LIMIT ?"
        params.append(limit)
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params)]

    def telemetry_near(self, ts: datetime) -> Optional[dict]:
        with self._lock:
            row = self.conn.execute(
                "SELECT *, abs(julianday(ts) - julianday(?)) AS dist FROM telemetry ORDER BY dist LIMIT 1",
                (ts.isoformat(),)).fetchone()
        return dict(row) if row else None

    def entities(self, category: Optional[str] = None) -> list[dict]:
        sql, params = "SELECT data FROM entities", []
        if category:
            sql += " WHERE category = ?"
            params.append(category)
        sql += " ORDER BY first_seen"
        with self._lock:
            return [json.loads(r[0]) for r in self.conn.execute(sql, params)]

    def object_summary(self) -> list[dict]:
        """Distinct objects seen, grouped by entity (fallback: by label)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT coalesce(entity_id, label) AS key, label, category, object_type, count(*) AS sightings,"
                " min(ts) AS first_seen, max(ts) AS last_seen, group_concat(DISTINCT zone) AS zones"
                " FROM detections GROUP BY key ORDER BY first_seen").fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
            out = {
                "frames": one("SELECT count(*) FROM frames"),
                "detections": one("SELECT count(*) FROM detections"),
                "entities": one("SELECT count(*) FROM entities"),
                "alerts": one("SELECT count(*) FROM alerts"),
                "logs": one("SELECT count(*) FROM logs"),
                "first_ts": one("SELECT min(ts) FROM frames"),
                "last_ts": one("SELECT max(ts) FROM frames"),
            }
            out["alerts_by_severity"] = {r[0]: r[1] for r in self.conn.execute(
                "SELECT severity, count(*) FROM alerts GROUP BY severity ORDER BY max(severity_rank) DESC")}
            out["detections_by_category"] = {r[0]: r[1] for r in self.conn.execute(
                "SELECT category, count(*) FROM detections GROUP BY category ORDER BY 2 DESC")}
            out["frames_by_zone"] = {r[0]: r[1] for r in self.conn.execute(
                "SELECT zone, count(*) FROM frames GROUP BY zone ORDER BY 2 DESC")}
        return out

    # ----------------------------------------------------------- helpers
    def _attach_detections(self, rows: list[dict]) -> list[dict]:
        if not rows:
            return rows
        ids = [r["frame_id"] for r in rows]
        by_frame: dict[int, list[dict]] = {i: [] for i in ids}
        with self._lock:
            for i in range(0, len(ids), 900):  # stay below SQLite's variable limit
                chunk = ids[i:i + 900]
                marks = ",".join("?" * len(chunk))
                for d in self.conn.execute(
                        f"SELECT * FROM detections WHERE frame_id IN ({marks}) ORDER BY id", chunk):  # noqa: S608
                    dd = dict(d)
                    dd["attributes"] = json.loads(dd["attributes"] or "[]")
                    by_frame[dd["frame_id"]].append(dd)
        for r in rows:
            r["detections"] = by_frame.get(r["frame_id"], [])
        return rows

    @property
    def version(self) -> int:
        return self._version


_FTS_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {"the", "a", "an", "of", "at", "in", "on", "to", "and", "or", "all", "show", "me", "any", "events",
              "event", "frames", "frame", "find", "list", "with", "near", "is", "was", "were", "did", "there",
              "what", "when", "where", "which", "who", "how", "many", "times", "today", "please"}


def build_fts_query(text: str, mode: str = "and") -> str:
    """Turn free text into a safe FTS5 MATCH expression with synonym expansion.

    Every token is double-quoted, so user input can never inject FTS syntax.
    """
    tokens = [t for t in _FTS_TOKEN.findall(text.lower()) if t not in _STOPWORDS]
    groups = []
    for t in tokens:
        alts = SEARCH_SYNONYMS.get(t) or SEARCH_SYNONYMS.get(t.rstrip("s")) or [t]
        if t not in alts:
            alts = [t] + alts
        groups.append("(" + " OR ".join(f'"{a}"*' if len(a) > 2 else f'"{a}"' for a in alts) + ")")
    joiner = " AND " if mode == "and" else " OR "
    return joiner.join(groups)
