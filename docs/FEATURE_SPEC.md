# Feature Specification - Drone Security Analyst Agent

## Problem
A docked drone patrols a property several times a day and night. It produces hours of video and thousands of
telemetry samples. Nobody watches all of it. Incidents get noticed late or not at all, and answering a simple
question ("did that blue pickup come back?") means scrubbing through footage.

## Value to property owners
**The agent turns the drone from a camera into a security analyst that never sleeps.**

* **Enhances security with automated 24/7 monitoring.** Every frame is analysed in under 1 ms and the agent alerts
  within the same frame: loitering at night, fence climbing, tampering, unknown vehicles, smoke.
* **Fewer missed incidents, fewer false alarms.** Context-aware rules care about *who* (an unknown or a known
  vehicle), *where* (restricted zone, entry point), *when* (after hours) and *for how long* (dwell time). Cooldowns
  stop alert storms.
* **Searchable memory of the property.** Every frame is indexed by time, object, colour, zone and entity, and owners
  ask in plain English: "show all truck events", "what happened between 2 and 3 am?".
* **Actionable, not just observational.** Each alert carries a recommended action. The agent also recommends
  preventive measures from patterns, such as "increase night patrols over the perimeter fence".
* **Drone health and compliance.** Low battery, geofence breaches and altitude-limit violations are flagged with the
  same mechanism.

## Users
* **Property owner / manager.** Gets alerts and daily summaries, and asks questions.
* **Security staff.** Respond to alerts, review the evidence frames, tune the rules.
* **Integrator / operator.** Connects the drone feed through the REST `/api/ingest` endpoint and connects alert sinks.

## Key requirements
| # | Requirement | Acceptance criteria | Verified by |
|---|---|---|---|
| R1 | **Real-time detection and contextual logging.** Every frame and telemetry sample is processed as it arrives. Objects and activities are recognised and logged with time, zone and identity. | "Blue Ford F150 at garage, 12:00" is logged as `Blue Ford F-150 spotted at Garage, 12:00.` Repeat visits are linked to the same entity ("entered 2 times today"). p95 processing latency < 50 ms/frame. | `tests/test_pipeline.py`, `tests/test_tracking.py` |
| R2 | **Rule-based security and safety alerts.** Configurable rules with severity, time windows, zones, dwell and repeat conditions. No duplicate floods. | A person loitering at the main gate at 00:01 raises a HIGH alert. The same behaviour at 14:00 does not. Fence climbing and smoke are CRITICAL. Known resident vehicles do not trigger the unknown-vehicle rule. | `tests/test_alerts.py` |
| R3 | **Frame-by-frame index, queryable by time and object.** Every frame is stored with its timestamp, detections and telemetry. | `query --object truck` returns all 9 truck frames. Time-of-day queries wrap midnight. Keyword, semantic and hybrid search work. 50,000 frames query in tens of ms. | `tests/test_indexing.py`, `dsa benchmark` |
| R4 *(bonus)* | **Summaries and follow-up Q&A.** | A one-sentence summary of the video. "Show all truck events" then "When did it leave?" returns 14:10. | `tests/test_agent.py` |

## Out of scope for the prototype
Live RTSP ingestion from real drone hardware, licence-plate OCR, multi-property tenancy, user authentication, and
notification delivery (SMS / push). The sink interface is in place for the last of these.

## Success metrics (for a pilot)
Mean time to alert < 2 s from frame capture. > 90% of true incidents alerted. < 1 false alert per night per property.
Daily summary read rate. Share of owner questions answered without opening the footage.
