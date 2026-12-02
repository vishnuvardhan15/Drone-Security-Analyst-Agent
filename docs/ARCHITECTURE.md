# Architecture & Design Decisions

![architecture](diagrams/architecture.png)

## 1. Data pipeline

The architecture has five layers. Each layer talks to the next only through Pydantic models defined in
`dsa/models.py`, so any layer can be swapped or tested on its own.

| Layer | Module | Responsibility |
|---|---|---|
| Inputs | `simulation/` | Load scenarios (JSON, or the assignment's TXT format). Simulate telemetry: position over the zone, altitude, heading, speed, battery drain while flying and recharge in the dock. Allow scripted anomalies. |
| Perception | `property.py`, `perception/` | GPS to zone and geofence. Frame to `Detection`s: offline text parser, LLM structured output, or a VLM caption parsed by the same parser. |
| Context & reasoning | `tracking/`, `alerts/`, `context/` | Entity re-identification, entry and dwell bookkeeping, rule evaluation with cooldown, hierarchical memory. |
| Storage | `indexing/` | SQLite frame index with FTS5. TF-IDF semantic search and RRF hybrid search. |
| Interfaces | `agent/`, `api/`, `cli.py` | Analyst agent (LLM or offline), REST + SSE dashboard, CLI, alert sinks. |

### Per-frame flow
![pipeline](diagrams/frame_pipeline.png)

```mermaid
flowchart TD
  P[Sensor packet: frame + telemetry] --> Z[Resolve zone & geofence]
  Z --> TR[Telemetry rules: battery / altitude / geofence]
  TR --> A[Analyze frame -> detections]
  A --> L{for each detection}
  L --> T[Tracker: entity id, entries today, dwell]
  T --> LOG[Contextual log line]
  LOG --> R[Detection rules + cooldown]
  R -->|fired| AL[Alert + recommendation]
  R --> I[(SQLite index: frame, detections, telemetry, logs, alerts)]
  AL --> I
  I --> C[Context memory] --> S[Sinks: console, JSONL, SSE dashboard]
```

### Agent flow
![agent](diagrams/agent_flow.png)

### Data model
![schema](diagrams/data_model.png)

## 2. Key design decisions and why

### D1 - Text is the contract between perception and reasoning
The brief simulates frames as text ("Frame 1: Blue truck at gate"). In production a VLM turns pixels into the same
kind of text. Making text the contract means the tracker, rules, index and agent are **identical** for simulated and
real video. Swapping the captioner (BLIP to a larger VLM) touches one class. *Trade-off:* a caption loses some visual
detail, such as exact boxes and appearance embeddings. The `Detection` model leaves room for those fields later.

### D2 - Deterministic core, LLM at the edges
Alerts must be fast (sub-millisecond), reproducible and explainable to a security guard ("rule `night_loitering`:
person, main gate, 22:00-05:00, dwell ≥ 60 s"). Parsing, tracking and rules are therefore deterministic. LLMs are
used where flexibility matters and a mistake is cheap: answering questions, parsing unusual captions
(`DSA_ANALYZER=llm`) and writing rules from plain English. **Every LLM output is schema-validated and every LLM path
has an offline fallback**, so an outage or a bad generation never stops monitoring.

### D3 - Declarative YAML rules
Rules are data (`config/alert_rules.yaml`). Each has `when` (all conditions must hold), `any_of` (at least one must
hold), a message template, severity, cooldown and a recommendation. Pydantic validates them at load time; unknown
fields, a bad id, or a telemetry rule without a telemetry condition are rejected. The vocabulary covers category,
object type, zone, restricted zone, action, colour, time window (wrapping midnight), minimum dwell, entries today,
entry event, unknown vehicle, count and new entity. *Why not an LLM judging every frame?* Cost, latency, and an
alert decision that cannot be explained.

### D4 - Tracking gives the agent memory across frames
Single frames cannot answer "entered twice today" or "loitering". The tracker re-identifies entities by compatible
attributes: missing attributes never conflict, so "blue truck" is later refined to "blue Ford F-150". How far back a
match may reach depends on how distinctive the detection is: make/model matches across the day, a colour alone
within 2 hours, an anonymous "person" only nearby in time and zone. From these matches it derives entries (with
10-minute de-duplication), visits, and **dwell time**, which the loitering rules need.

### D5 - SQLite + FTS5 frame index (the cross-domain element)
Requirements: query by time and by object, keyword search, zero setup for the evaluator. SQLite gives:

* B-tree indexes on `ts`, `tod` (time of day), `zone`, `(object_type, ts)`, `(entity_id, ts)`.
* An `EXISTS` sub-query, so combined filters apply to the *same* detection ("blue" AND "truck" AND "garage").
* Time-of-day windows that wrap midnight (`tod >= '22:00' OR tod <= '05:00'`).
* An **FTS5** virtual table kept in sync by triggers. It ranks with BM25 and uses porter stemming. User text is
  tokenised and every token is quoted, so FTS syntax cannot be injected.
* A **semantic layer**: TF-IDF over word 1-2-grams plus character 3-5-grams, so "F150" matches "F-150" and typos
  are tolerated. Synonym and verb expansion means "jumping" finds "climbing".
* **Hybrid search**: Reciprocal Rank Fusion of BM25 and cosine rankings.

*Scaling path:* the same schema moves to Postgres (+ pgvector for CLIP or sentence embeddings) when many drones
report to one server. Video keyframes would go to object storage, with only their paths in the index.

### D6 - Hierarchical context management for the LLM
A day can mean thousands of frames, too many for any prompt. `ContextManager` keeps four tiers:

1. **all alerts**;
2. **one fact line per entity**, ranked by relevance to the question;
3. **an hourly digest**, with hours older than `detail_hours` compressed to daily lines;
4. **the last N events verbatim**.

`build()` packs these tiers into a character budget (default 6,000), with shares per tier and any unused share
rolling over to the next. The LLM therefore always sees long-range facts (the intruder at 02:30) plus recent detail.
Exact lookups go through tools rather than the prompt. The memory can be rebuilt from the index, so a new process,
such as the CLI `ask` command, has the same context.

### D7 - Agent design: tools + context, grounded answers
* **LLM mode:** a ReAct-style loop built directly on `langchain-core`: `bind_tools`, then run the tool calls, then
  return `ToolMessage`s. It works with any tool-calling chat model (OpenAI, Anthropic, Ollama) and avoids depending
  on fast-moving agent-framework APIs. Tool results are truncated JSON. Errors are returned to the model so it can
  recover. Session history enables follow-ups.
* **Offline mode:** ordered regex intent classes, slot extraction that reuses the perception lexicon (target, zone,
  time window), and conversation memory for pronouns ("it", "they"). It calls the same tools.
* Both modes cite **evidence frame ids**.

### D8 - Keyframe sampling for real video
Captioning every frame at 30 fps is wasteful. The sampler takes 1 fps, then keeps a frame only when the share of
changed pixels (on a blurred 160×90 grayscale frame) is above a threshold. A heartbeat keyframe every N seconds
still re-checks a person standing still. On the synthetic test clip this skips all static seconds. On real
surveillance footage, which is mostly static, the saving is much larger.

### D9 - Why BLIP + CLIP (and not just one)?
* **BLIP** is *generative*: it writes open captions ("a blue pickup truck parked by a garage"). That is what the frame
  log, the search index and the text parser need.
* **CLIP** is *discriminative*: it cannot write captions, but it scores an image against a fixed list of
  security-relevant prompts ("a person climbing a fence", "smoke or fire") and is good at confirming specific
  classes that captions often omit.
* So BLIP describes, and CLIP's top tags are appended for recall on critical classes. Both are small enough for CPU.
  A larger VLM (LLaVA, Qwen-VL, GPT-4o or Claude vision) can replace the captioner behind the same `Captioner`
  protocol.

## 3. Assumptions
* A single property. Zones are circles in local metres plus a perimeter band inside the boundary polygon
  (`config/property.yaml`).
* Timestamps are local property time. "Today" means the calendar day of the frame.
* Each analysed frame comes with the nearest telemetry sample (a `SensorPacket`).
* An entry is an explicit *enter* action, not mere presence. This avoids counting a parked car on every patrol.
* Known vehicles (residents, staff) are listed in the property config and excluded from unknown-vehicle rules.
* Simulated battery model: 1.2 %/min drain in flight, 2.5 %/min charge in the dock, docked when the gap is > 10 min.

## 4. Security & robustness
* All inputs are validated at the boundary (Pydantic). API bodies have length limits; IDs and modes use patterns.
* SQL queries are always parameterised. FTS queries are built from quoted tokens.
* Scenario file access is restricted to `data/scenarios/`, which stops path traversal (covered by a test).
* A failing sink or LLM call never stops the pipeline (both covered by tests).
* No secrets in code; keys are read from `.env`, which is git-ignored.
