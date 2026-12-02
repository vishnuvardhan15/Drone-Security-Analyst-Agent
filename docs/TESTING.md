# Testing & Validation

## How to run
```bash
python -m pytest                     # core install: 108 passed, 1 skipped (VLM test needs requirements-vlm.txt)
python -m pytest -v                  # with test names
python -m dsa benchmark --frames 50000 --days 14
python scripts/vlm_offline_smoke.py  # VLM adapters on tiny local models (needs requirements-vlm.txt)
```

**Verified results** (raw output saved in [`docs/results/`](results)):

| Environment | Result |
|---|---|
| Python 3.13, core + dev deps | 108 passed, 1 skipped in ~4 s |
| Python 3.11, fresh venv from `requirements-dev.txt` + `requirements-vlm.txt` (torch 2.15, transformers 5.24) | **109 passed** in ~8 s ([test_report.txt](results/test_report.txt)) |
| `ruff check dsa tests scripts` | all checks passed |

## Test strategy

Testing is layered so a failure points straight at its cause:

1. **Unit tests per layer.** Parser, property geometry, simulator, tracker, rules, index, agent tools.
2. **Golden end-to-end scenario.** `data/scenarios/day_scenario.json` scripts 11 incidents among routine scenes. The
   test asserts the **exact** list of (time, rule) alerts, so a false positive fails the build as surely as a
   missed alert.
3. **Assignment samples as acceptance tests.** The brief's examples appear verbatim: "truck logged correctly",
   "alert triggered at midnight", the expected log line, the expected alert, "show all truck events", and the
   TXT input format.
4. **Dynamic inputs.** Live `/api/ingest` frames, random scenarios from the generator, paraphrased questions,
   follow-ups, malformed input.
5. **Failure and emergency handling.** LLM outage falls back to offline answers; a broken sink does not stop the
   pipeline; invalid rules are rejected; path traversal and FTS injection are blocked; critical alerts fire for
   breach, tampering and smoke.
6. **Scale.** The benchmark measures throughput and query latency at 20k-50k frames.

## Test inventory (109 tests)

| File | # | What it proves |
|---|---|---|
| `test_perception.py` | 13 | **Truck logged correctly** (Blue Ford F150 → truck/blue/Ford/F-150/enter/main_gate). Short brief-style text ("Blue truck at gate"). Model implies type. Clothing, roles, groups. Action priority. "parking lot" not parsed as *park*. Ambiguous models need a make. Negation ("no activity"). Hazards. Vehicle cues. LLM analyzer with structured output **and its fallback on LLM failure**. |
| `test_property_and_simulation.py` | 10 | GPS→zone round trip for every zone. Perimeter band. Geofence. Aliases. Known-vehicle list. JSON and TXT loaders, plus their validation errors. Telemetry simulation (scripted low battery, altitude, geofence drift, recharge in dock). Deterministic generator. |
| `test_tracking.py` | 8 | **Same F-150 enters twice**, counted as 2. Consecutive "entering" frames count once. "Blue truck" refined to "Blue Ford F-150". Conflicting colours stay separate entities. Dwell accumulates and resets. Different people are not merged. Anonymous-person matching limits. Memory pruning. |
| `test_alerts.py` | 16 | **Alert triggered at midnight**: loitering at 00:01 after 65 s dwell, not at 30 s. Same behaviour at 14:00 gives no alert. Perimeter breach is critical at any hour. Tampering + restricted zone after hours. Workers at the warehouse in the day give no alert. Smoke is critical with a recommendation. Unknown vs known vehicle at night. Repeat entry. Cooldown de-duplication. Telemetry rules. Midnight-wrapping windows. Invalid rule rejection. Natural-language rule compiler. YAML round trip. |
| `test_indexing.py` | 10 | **"Show all truck events"** returns 9 frames. Absolute time range. Time-of-day window across midnight. Combined filters on the same detection. Make/model normalisation. Entity and alert filters. FTS5 synonyms. **FTS injection safety**. Semantic paraphrase search. Hybrid ranking. Stats. |
| `test_pipeline.py` | 9 | Expected log `Blue Ford F-150 spotted at Garage, 12:00.` Expected alert `Person in dark hoodie loitering at Main Gate, 00:01.` **Exact alert set (11, no false positives)**. Entry times 07:45 / 17:20. Entities persisted. p95 latency < 50 ms. Assignment TXT feed. JSONL audit sink. Broken sink tolerated. |
| `test_agent.py` | 27 | Intent classification (10 cases). One-sentence and detailed summary. "What objects were in the video?" Entry counting with evidence. **Follow-ups** ("When did it leave?" → 14:10, "Where else was it seen?", "Where did they go?"). Time-window questions. Night alerts. Prioritised recommendations. Semantic fallback. Unknown entity. **LangChain tool loop** with a scripted tool-calling model (tool executed, result fed back, context in the system prompt, history kept). Tool errors returned to the model. **LLM outage falls back to offline.** Bounded context. Target parsing. Tool schemas convert to the provider (OpenAI-format) schema. |
| `test_api.py` | 10 | Health + auto-load. Frames query (+422 on a bad time). Search and alerts. Ask with a follow-up. **Live ingest raises a perimeter-breach alert**. Summary, entities, recommendations, rules, context. **Path traversal blocked**. Run + SSE stream (54 frame events + done). Dashboard served. Property map. |
| `test_video_and_scale.py` | 5 | Keyframes skip static footage and keep motion. Heartbeat keyframes. **Video → captions → pipeline → index → alert** (stand-in captioner). VLM analyzer on image frames. Benchmark of 3,000 frames: > 200 fps, fast queries. |
| `test_vlm_optional.py` | 1 | BLIP + CLIP adapters run through real `transformers` on tiny random models. |

## Emergency-response scenarios (from the golden day)

| Time | Input frame(s) | Expected → actual |
|---|---|---|
| 00:00:20-00:01:25 | Person in dark hoodie standing / looking / lingering at the main gate | HIGH `night_loitering` at 00:01 (dwell 1m05s) ✔ |
| 02:30-02:33 | Person in black jacket climbs the fence, runs to the warehouse, tries the door, leaves | CRITICAL `perimeter_breach` 02:30, CRITICAL `tampering` + HIGH `restricted_zone_after_hours` 02:31; the second climb at 02:33 is suppressed by cooldown ✔. The agent recommends treating PER-002 as an active intruder (critical alerts in 2 zones). |
| 07:45 / 17:20 | Blue Ford F150 enters, leaves 14:10, enters again | entries #1, #2; LOW `repeat_vehicle_entry` at 17:20 ✔ |
| 19:01 | battery 18%, mode returning | MEDIUM `low_battery` ✔ |
| 19:40 | Smoke rising from the warehouse roof | CRITICAL `fire_smoke`, recommendation "call the fire service" ✔ |
| 21:30 / 21:31 | Drift 40 m south of the gate / altitude 135 m | HIGH `geofence_breach`, HIGH `altitude_violation` ✔ |
| 22:45-22:55 | Black sedan, headlights off, idling by the fence | MEDIUM `unknown_vehicle_night` 22:45, HIGH `vehicle_loitering` 22:51 (6m30s) ✔ |
| routine | Guard, courier, gardener, workers, resident Innova, dog, cat | no alerts ✔ |

## Sample agent conversation (verified output)

Full transcript: [results/agent_conversation.txt](results/agent_conversation.txt).

```
USER> Show all truck events
AGENT 9 frame(s) for truck:  #20 07:45 Main Gate  Blue Ford F150 pickup truck entering through the main gate ...
USER> When did it leave?
AGENT Blue Ford F-150 left at 14:10.
USER> How many times did the blue F150 enter today?
AGENT Blue Ford F-150 (VEH-002) entered 2 time(s) today (at 07:45, 17:20); left 1 time(s) at 14:10. Seen 9 times in total.
USER> someone jumping over the wall
AGENT Closest matching frames (semantic search): #11 02:30 Perimeter Fence  Person in black jacket climbing over ...
```

## Scalability test (verified, 50,000 frames / 14 days, one CPU core)

Raw output: [results/benchmark_50k.json](results/benchmark_50k.json)

| Metric | Value |
|---|---|
| Pipeline throughput | **3,921 frames/s** (mean 0.25 ms, p95 0.58 ms per frame, including the SQLite write) |
| Index | 50,000 frames, 43,497 detections, 4,325 entities, 5,347 alerts, 45 MB on disk |
| Structured query: all truck frames | 24 ms |
| People at night (time-of-day wrap) | 12 ms |
| FTS5 keyword search | 1.5 ms |
| Semantic (TF-IDF) / hybrid query | 68 ms / 71 ms (index build 3.7 s once, rebuilt only after new writes) |
| Offline agent question / one-sentence summary | 35 ms / 58 ms |

A drone analysing about 1 keyframe per second produces ~86k frames a day. Processing keeps up with real time by
three orders of magnitude, so in production the bottleneck is VLM captioning, not the agent. That is why keyframe
sampling exists. Rebuilding the TF-IDF index takes seconds at 50k frames. For long-running deployments the next
step would be an incremental vector index (pgvector / FAISS).

## What was NOT verified (honest limitations)
* **Live LLM provider calls** (OpenAI / Anthropic / Ollama): no API key or Ollama server was available during
  development. What was verified: the LangChain tool loop with a scripted `BaseChatModel`, tool-schema conversion,
  and the automatic offline fallback.
* **Caption quality of the pretrained BLIP/CLIP weights on real footage**: Hugging Face downloads were blocked in
  the development sandbox. The adapter code ran with the real `transformers` 5.24 / `torch` 2.15 on tiny random
  models, and `dsa video` ran end-to-end that way on the synthetic clip (12/20 sampled frames kept as keyframes,
  captions indexed).
* **Accuracy at scale**: the text parser was evaluated on the scenario vocabulary, not on a labelled corpus of
  real captions.
