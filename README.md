# Drone Security Analyst Agent

A working prototype of an AI agent for a **docked security drone** that patrols a fixed property. It processes
drone **telemetry** and **video frames** in real time, recognises and **tracks** objects and activities, raises
**rule-based security and safety alerts**, **indexes every frame** for search, and answers the owner's questions
through an **analyst agent** (LangChain tool-calling LLM, or a fully offline agent).

```
Blue Ford F-150 spotted at Garage, 12:00.                                    <- contextual log
ALERT [HIGH] Person in dark hoodie loitering at Main Gate, 00:01.            <- real-time alert
$ dsa query --object truck      -> every truck frame, with time, zone, entity  <- indexed frames
$ dsa ask "How many times did the blue F150 enter today?"
  Blue Ford F-150 (VEH-002) entered 2 time(s) today (at 07:45, 17:20); left 1 time(s) at 14:10.
```

The whole demo runs **offline on a laptop**. It needs no API key, no GPU and no model download. LLM and VLM
backends are optional plug-ins.

| Assignment item | Where |
|---|---|
| Feature spec (value + key requirements) | [docs/FEATURE_SPEC.md](docs/FEATURE_SPEC.md) |
| Architecture + design artifacts | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/diagrams/](docs/diagrams) |
| Prototype (Python) | [`dsa/`](dsa) |
| Simulated frames + telemetry | [data/scenarios/](data/scenarios), [`dsa/simulation/`](dsa/simulation) |
| AI-generated component | [config/alert_rules.yaml](config/alert_rules.yaml), [lexicon](dsa/perception/lexicon.py), see [docs/AI_TOOLS.md](docs/AI_TOOLS.md) |
| Frame-by-frame indexing | [`dsa/indexing/`](dsa/indexing) (SQLite + FTS5 + TF-IDF hybrid search) |
| QA / test cases | [`tests/`](tests) (109 tests), [docs/TESTING.md](docs/TESTING.md) |
| VLM scripts | [`dsa/perception/vlm.py`](dsa/perception/vlm.py), [`dsa/perception/video.py`](dsa/perception/video.py) |
| LangChain agent | [`dsa/agent/llm_agent.py`](dsa/agent/llm_agent.py) |
| Context management | [`dsa/context/manager.py`](dsa/context/manager.py), [`dsa/tracking/tracker.py`](dsa/tracking/tracker.py) |
| Bonus: video summary + follow-up Q&A | `dsa summary`, `dsa chat` |
| PDF report | [docs/Drone_Security_Analyst_Agent_Report.pdf](docs/Drone_Security_Analyst_Agent_Report.pdf) |

---

## 1. Quick start (5 minutes)

### Prerequisites
* **Python 3.10 or newer** (tested on 3.11 and 3.13). Check with `python --version` (or `python3 --version`).
* Git, to clone the repository.
* About 300 MB of disk for the core dependencies. The optional VLM extra needs about 3 GB more.

### Install

```bash
git clone <your-private-repo-url> drone-security-agent
cd drone-security-agent

python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt      # core + test tools
cp .env.example .env                     # optional; Windows: copy .env.example .env
```

### Run

```bash
python -m dsa demo        # processes the demo day, then asks the agent six questions
```

Or step by step:

```bash
python -m dsa run                                   # stream the 24 h scenario: logs + alerts
python -m dsa alerts                                # all alerts
python -m dsa query --object truck                  # "show all truck events"
python -m dsa ask "How many times did the blue F150 enter today?"
python -m dsa chat                                  # interactive, follow-up questions work
python -m dsa serve                                 # dashboard: http://127.0.0.1:8000
```

Once installed in editable mode (`pip install -e .`) you can type `dsa` instead of `python -m dsa`.

### Test

```bash
python -m pytest              # 108 passed + 1 skipped (the VLM test runs once requirements-vlm.txt is installed)
python -m dsa benchmark       # scalability test: 20,000 frames over 7 days
```

---

## 2. What it does

| Capability | How |
|---|---|
| **Telemetry processing** | GPS is converted to named zones (Main Gate, Warehouse...) with geofence checks. Battery, altitude and geofence rules run on every sample. |
| **Frame analysis** | Each frame description becomes structured detections: object, colour, make/model, clothing or role, action, zone and count. Works on simulated text, on LLM output, or on VLM captions of real video. |
| **Tracking / context** | Entities are re-identified across frames (`VEH-002 Blue Ford F-150`). The tracker counts entries per day and dwell time per zone, which loitering detection needs. |
| **Real-time alerts** | 11 declarative YAML rules: loitering at night, perimeter breach, tampering, after-hours restricted zone, unknown vehicle at night, vehicle idling, repeat entries, smoke/fire, low battery, geofence breach, altitude limit. Severity, cooldown de-duplication and a recommended action come with each alert. |
| **Frame index** | SQLite with B-tree indexes: query by time, time-of-day (wraps midnight), object, colour, make, zone, action, entity, alert. FTS5 keyword search (BM25), TF-IDF semantic search, and a hybrid of the two (Reciprocal Rank Fusion). |
| **Analyst agent** | Answers questions using tools over the index, with session memory for follow-ups ("When did *it* leave?"). Uses a LangChain tool-calling LLM if configured, otherwise an offline intent router. Falls back automatically if the LLM fails. |
| **Summaries (bonus)** | A one-sentence summary of the whole video, plus a detailed report: incidents, entities, timeline and drone health. |
| **Recommendations** | Prioritised actions from fired rules and cross-alert patterns, e.g. repeated night activity in a zone, or an intruder seen across zones. |
| **Natural-language rules** | `dsa rules suggest "alert me if anyone is near the warehouse after 10pm"` produces a validated YAML rule. |
| **Interfaces** | CLI, REST API (OpenAPI docs at `/docs`) and a live dashboard that streams the feed over Server-Sent Events. |
| **Real video (optional)** | OpenCV picks keyframes by motion, BLIP captions them (CLIP zero-shot tags are optional), and the captions go through the same pipeline. |

### Sample output (verified; full file: [docs/results/sample_run_output.txt](docs/results/sample_run_output.txt))

```
00:01:25  LOG   Person in dark hoodie loitering at Main Gate, 00:01 (present 1m 05s).
00:01:25  ALERT HIGH     Person in dark hoodie loitering at Main Gate, 00:01.
02:30:15  ALERT CRITICAL Perimeter breach: Person in black jacket climbing at Perimeter Fence, 02:30.
02:31:20  ALERT CRITICAL Possible break-in: Person in black jacket tampering with an entrance at Warehouse, 02:31.
07:45:10  LOG   Blue Ford F-150 entered at Main Gate, 07:45 (entry #1 today, first sighting).
12:00:00  LOG   Blue Ford F-150 spotted at Garage, 12:00.
17:20:00  LOG   Blue Ford F-150 entered at Main Gate, 17:20 (entry #2 today).
17:20:00  ALERT LOW      Blue Ford F-150 entered 2 times today (latest 17:20).
19:40:00  ALERT CRITICAL Safety hazard: smoke detected at Warehouse, 19:40.

Summary: Across 54 frames (00:00-23:50) the drone tracked 7 vehicles, 9 people, 4 animals and raised 11 alerts
(3 critical), most notably a perimeter breach at 02:30 (Perimeter Fence), a break-in attempt at 02:31 (Warehouse)
and smoke/fire at 19:40 (Warehouse); the Blue Ford F-150 entered 2 times.
```

![dashboard](docs/screenshots/dashboard_overview.png)

---

## 3. Commands

| Command | Purpose |
|---|---|
| `python -m dsa run [--scenario FILE] [--realtime --speed 600] [--quiet]` | Process a scenario (`.json`, or `.txt` in the assignment's `Frame 1: ... \| Time: 00:01, Location: Gate` format). Resets the index. |
| `python -m dsa demo` | Run the scenario, then ask sample questions. |
| `python -m dsa query --object truck --zone garage --from 06:00 --to 18:00` | Structured frame query. Other filters: `--category --color --make --model --action --entity --text --alerts-only --json`. |
| `python -m dsa search "person near the fence at night" [--mode hybrid\|semantic\|keyword]` | Free-text search over frames. |
| `python -m dsa alerts [--min-severity high] [--from 22:00 --to 05:00]` | List alerts. |
| `python -m dsa entities [--category vehicle]` | List tracked entities. |
| `python -m dsa summary [--detailed]` | Video / day summary. |
| `python -m dsa recommend` | Prioritised recommendations. |
| `python -m dsa ask "..."` / `python -m dsa chat` | Ask the agent; `chat` keeps context for follow-ups. |
| `python -m dsa rules list\|validate\|suggest "<plain English>" [--save]` | Manage rules. |
| `python -m dsa simulate --frames 5000 --days 3 --out data/scenarios/big.json` | Generate a random scenario. |
| `python -m dsa video --input clip.mp4 --zone main_gate [--clip]` | Real video through BLIP (needs `requirements-vlm.txt`). |
| `python -m dsa serve [--port 8000]` | REST API and dashboard. |
| `python -m dsa benchmark [--frames 50000 --days 14]` | Scalability test. |

Global option: `--db PATH` selects the SQLite index (default `data/dsa.db`). `-v` turns on debug logging.

### REST API (after `python -m dsa serve`; interactive docs at http://127.0.0.1:8000/docs)

```bash
curl "http://127.0.0.1:8000/api/frames?object=truck"
curl "http://127.0.0.1:8000/api/alerts?min_severity=high"
curl -X POST http://127.0.0.1:8000/api/ask -H "Content-Type: application/json" \
     -d '{"question": "Show all truck events", "session_id": "me"}'
curl -X POST http://127.0.0.1:8000/api/ingest -H "Content-Type: application/json" \
     -d '{"description": "Person in red jacket climbing over the perimeter fence", "zone": "fence"}'
```

`/api/ingest` is the live hook: a drone gateway posts one frame description, and optionally telemetry, per call.
The response carries the detections and any alerts it raised.

---

## 4. Optional: LLM agent (OpenAI / Anthropic / Ollama)

```bash
pip install -r requirements-llm.txt
# in .env:
DSA_LLM_PROVIDER=openai          # or anthropic / ollama
OPENAI_API_KEY=sk-...            # or ANTHROPIC_API_KEY=...; Ollama needs no key
DSA_LLM_MODEL=                   # optional; blank = provider default in dsa/llm.py
DSA_ANALYZER=llm                 # optional: also use the LLM to parse frame descriptions
```

The agent then becomes a LangChain tool-calling loop. The system prompt holds the hierarchical context (alerts,
entity facts, hourly digest, recent events), and nine tools query the index. If the provider package or key is
missing, or a call fails, the app logs a warning and answers with the offline agent. The tool loop is tested with a
scripted chat model. A live provider call was **not** run in development, because no API key was available; see
[docs/TESTING.md](docs/TESTING.md).

## 5. Optional: real video with a VLM (BLIP + CLIP)

```bash
pip install -r requirements-vlm.txt        # torch + transformers (about 3 GB)
python scripts/make_sample_video.py        # synthetic clip that tests the mechanics
python scripts/vlm_offline_smoke.py        # checks the BLIP/CLIP code with tiny local models (no download)
python -m dsa video --input path/to/drone_clip.mp4 --zone main_gate --start 2026-12-01T23:00:00 --clip
```

The first run downloads `Salesforce/blip-image-captioning-base` (about 1 GB) and, with `--clip`,
`openai/clip-vit-base-patch32`. Only keyframes are captioned. Their images go to `logs/keyframes/`, and each caption
is indexed against its frame. Good free test footage: VIRAT Video Dataset, UCF-Crime (surveillance), or any
CC0 aerial clip from Pexels or Pixabay.

---

## 6. Design decisions (summary; details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))

1. **Text as the interface between perception and reasoning.** The assignment simulates frames as text. With real
   video, a VLM produces that same text. Everything downstream (tracker, rules, index, agent) is therefore identical
   for simulated and real footage, and each layer can be tested on its own.
2. **Deterministic core, LLM at the edges.** Alerts must be fast, explainable and reproducible, so detection
   parsing, tracking and rules are deterministic (under 1 ms per frame). LLMs add flexibility where it is safe:
   free-form questions, parsing unusual captions, and writing rules from plain English. Every LLM output is
   validated by Pydantic, and every LLM path has an offline fallback.
3. **Declarative YAML rules** rather than hard-coded `if` statements. Security staff can tune thresholds, every rule
   is validated at load time, and rules can be generated from plain English.
4. **SQLite + FTS5** for the frame index. It needs zero setup and is a single portable file. Writes are ACID, B-tree
   indexes handle structured queries, and BM25 handles text. The schema ports directly to Postgres + pgvector for a
   fleet of drones.
5. **Hybrid search (BM25 + TF-IDF, Reciprocal Rank Fusion).** Keyword search is precise ("F150"), similarity search
   handles paraphrases ("someone jumping the wall" finds "climbing over the perimeter fence"), and RRF fuses the two
   without score calibration.
6. **Hierarchical context memory for the LLM.** The prompt holds alerts, entity facts, an hourly digest and recent
   events, all under a character budget. The agent reasons over the whole video, not just the last frames, and the
   prompt size stays bounded however long the drone flies.
7. **Grounded agent.** The agent answers only from tool results and cites frame ids as evidence.

## 7. AI tools used (details in [docs/AI_TOOLS.md](docs/AI_TOOLS.md))

The project was built with an AI coding assistant (Claude, used agentically: it read the brief, proposed the
architecture, wrote code and tests, ran them and fixed the failures). AI-generated components called out in the
code include the alert rule set, the perception lexicon and the LangChain agent prompt. The tests found real bugs
in AI-written code, for example "parking lot" being parsed as the action *park*, and a guard and a man in a grey
jacket being merged into one person. Those bugs were fixed and the tests are kept as regressions.

## 8. Project structure

```
drone-security-agent/
├── config/
│   ├── alert_rules.yaml        # declarative security/safety rules (AI-drafted, reviewed, tested)
│   └── property.yaml           # zones, geofence, max altitude, known vehicles
├── data/scenarios/
│   ├── day_scenario.json       # 24 h demo: 54 frames, 11 scripted incidents
│   └── assignment_sample.txt   # the brief's "Frame 1: ... | Time: 00:01, Location: Gate" format
├── dsa/
│   ├── models.py               # Pydantic data models (Telemetry, Frame, Detection, Alert ...)
│   ├── config.py, llm.py       # settings (.env) and the LLM provider factory
│   ├── property.py             # GPS -> zone, geofence, aliases
│   ├── simulation/             # scenario loaders, telemetry simulator, random generator
│   ├── perception/             # text parser, LLM parser, BLIP/CLIP VLM, keyframe sampler
│   ├── tracking/               # entity re-identification, entries, dwell
│   ├── alerts/                 # rule schema, engine, natural-language rule compiler
│   ├── indexing/               # SQLite/FTS5 store, semantic + hybrid search
│   ├── context/                # hierarchical context memory for the agent
│   ├── agent/                  # tools, offline agent, LangChain agent, summaries, recommendations
│   ├── pipeline.py             # per-frame orchestration + sinks
│   ├── runtime.py, cli.py      # wiring and CLI
│   ├── api/                    # FastAPI server + static dashboard
│   └── benchmark.py            # scalability benchmark
├── tests/                      # 109 pytest tests
├── scripts/make_sample_video.py
└── docs/                       # spec, architecture, testing, AI tools, demo script, diagrams, screenshots, report
```

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` / wrong version | Use `python3` (macOS/Linux) or `py -3.11` (Windows). Python 3.10+ is required. |
| `ModuleNotFoundError: No module named 'dsa'` | Run commands from the project root, or `pip install -e .`. |
| `ModuleNotFoundError: fastapi / sklearn ...` | Activate the venv, then `pip install -r requirements-dev.txt`. |
| PowerShell will not activate the venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry. |
| `dsa query` / `ask` return nothing | The index is empty: run `python -m dsa run` first. |
| Port 8000 already in use | `python -m dsa serve --port 8010` |
| `LLM provider ... not configured` warning | Expected without an API key; the offline agent answers. Set the key in `.env` to use the LLM. |
| `BLIP needs extra packages` | `pip install -r requirements-vlm.txt` (video only). The existing index is not touched. |
| `database is locked` | Two processes are writing the same DB. Stop `serve`, or use `--db other.db`. |
| Colours look like `\033[...` on old Windows terminals | Set `NO_COLOR=1`, or use Windows Terminal. |

## 10. Known limitations

* The text parser is lexicon-based. Phrasings outside its vocabulary are missed; `DSA_ANALYZER=llm` handles
  free-form captions.
* Re-identification is attribute-based (colour, make/model, clothing). Two identical blue F-150s would be merged.
  Production would add licence-plate OCR and appearance embeddings.
* The BLIP/CLIP code is verified against the real `transformers`/`torch` libraries using tiny, randomly initialised
  models (`scripts/vlm_offline_smoke.py`), and the full `dsa video` command ran end-to-end that way. The real
  pretrained weights could not be downloaded in the development sandbox, so caption *quality* on real footage is
  unverified. Run `dsa video` on a real clip to see it; see [docs/TESTING.md](docs/TESTING.md).
* Timestamps are naive local property time. One property per index.
