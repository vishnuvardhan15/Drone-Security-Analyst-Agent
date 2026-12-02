"""Build docs/Drone_Security_Analyst_Agent_Report.pdf (ReportLab).

Re-run after recording your demo videos to embed the links:
    1. paste the Google Drive links into VIDEO_LINKS below
    2. python scripts/build_report.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "Drone_Security_Analyst_Agent_Report.pdf"

# ---- fill these in after recording (Google Drive: "Anyone with the link can view") ----
VIDEO_LINKS = {
    "1. Problem & architecture": "<add link>",
    "2. Video processing & real-time alerts": "<add link>",
    "3. Frame indexing & queries": "<add link>",
    "4. Context summaries, agent Q&A & recommendations": "<add link>",
    "5. Scalability test & innovative features": "<add link>",
}
CANDIDATE = "<Your name>"

# ------------------------------------------------------------------ styles
FONT, FONT_B, MONO = "Helvetica", "Helvetica-Bold", "Courier"
_dv = Path("/usr/share/fonts/truetype/dejavu")
if (_dv / "DejaVuSans.ttf").exists():
    pdfmetrics.registerFont(TTFont("DV", str(_dv / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-B", str(_dv / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DVM", str(_dv / "DejaVuSansMono.ttf")))
    FONT, FONT_B, MONO = "DV", "DV-B", "DVM"

NAVY = colors.HexColor("#1b3a5c")
ACCENT = colors.HexColor("#2e86c1")
LIGHT = colors.HexColor("#eef4fa")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName=FONT_B, fontSize=16, textColor=NAVY, spaceBefore=6,
                    spaceAfter=8, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName=FONT_B, fontSize=12.5, textColor=NAVY, spaceBefore=8,
                    spaceAfter=4, keepWithNext=1)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontName=FONT, fontSize=10.5, leading=14.5, spaceAfter=5)
BUL = ParagraphStyle("BUL", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"))
CELL = ParagraphStyle("C", parent=BODY, fontSize=8.8, leading=11.2, spaceAfter=0)
CELLB = ParagraphStyle("CB", parent=CELL, fontName=FONT_B, textColor=colors.white)
CODE = ParagraphStyle("CODE", fontName=MONO, fontSize=7.6, leading=9.6, backColor=colors.HexColor("#f5f7f9"),
                      borderColor=colors.HexColor("#d0d7de"), borderWidth=0.5, borderPadding=5, leftIndent=4,
                      rightIndent=4, spaceBefore=4, spaceAfter=8)
CAP = ParagraphStyle("CAP", parent=SMALL, alignment=TA_CENTER, spaceAfter=10)

W = A4[0] - 4 * cm  # usable width


def P(text, style=BODY):
    return Paragraph(text, style)


def head(text, style):
    """Heading that never sits alone at the bottom of a page."""
    return [CondPageBreak(5 * cm if style is H1 else 4 * cm), Paragraph(text, style)]


def bullets(items):
    return [Paragraph(i, BUL, bulletText="•") for i in items]


def code(text, max_lines=None):
    lines = text.rstrip("\n").splitlines()
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines] + ["..."]
    wrapped = []
    for line in lines:
        while len(line) > 104:
            wrapped.append(line[:104])
            line = "    " + line[104:]
        wrapped.append(line)
    block = Preformatted("\n".join(wrapped), CODE)
    return KeepTogether([block]) if len(wrapped) <= 40 else block


def table(rows, widths, header=True, zebra=True):
    data = [[P(str(c), CELLB if (header and r == 0) else CELL) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d1da")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    t.setStyle(TableStyle(style))
    return t


def img(path, width_frac=1.0, max_h=None, caption=None):
    from PIL import Image as PILImage

    w_px, h_px = PILImage.open(path).size
    w = W * width_frac
    h = w * h_px / w_px
    if max_h and h > max_h:
        h = max_h
        w = h * w_px / h_px
    parts = [Image(str(path), width=w, height=h)]
    if caption:
        parts.append(P(caption, CAP))
    return KeepTogether(parts)


def read(p):
    return (ROOT / p).read_text(encoding="utf-8")


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 8)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "Drone Security Analyst Agent - FlytBase AI Engineer Assignment")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ------------------------------------------------------------------ content
def build():
    bench = json.loads(read("docs/results/benchmark_50k.json"))
    run_out = read("docs/results/sample_run_output.txt")
    convo = read("docs/results/agent_conversation.txt")
    summary_txt = read("docs/results/detailed_summary.txt")
    tests_txt = read("docs/results/test_report.txt")
    n_passed = tests_txt.strip().splitlines()[-2] if len(tests_txt.strip().splitlines()) > 1 else ""
    s = []

    # ---------------- cover
    s += [Spacer(1, 3.2 * cm),
          P("Drone Security Analyst Agent", ParagraphStyle("T", parent=H1, fontSize=28, leading=34,
                                                          alignment=TA_CENTER)),
          P("Prototype report - FlytBase AI Engineer assignment",
            ParagraphStyle("ST", parent=BODY, fontSize=14, alignment=TA_CENTER, textColor=ACCENT)),
          Spacer(1, 1.2 * cm),
          img(DOCS / "screenshots" / "dashboard_overview.png", 0.95),
          Spacer(1, 0.8 * cm),
          P(f"Candidate: {CANDIDATE}<br/>Date: {date.today():%d %B %Y}<br/>"
            "Stack: Python 3.10+, Pydantic, SQLite/FTS5, scikit-learn, LangChain, FastAPI, OpenCV, BLIP/CLIP",
            ParagraphStyle("M", parent=BODY, alignment=TA_CENTER)),
          PageBreak()]

    # ---------------- contents
    s += head("Contents", H1)
    toc = ["1. Project overview", "2. Problem statement & objectives", "3. Requirements extracted from the brief",
           "4. Feature specification", "5. Technologies & tool choices", "6. Architecture",
           "7. Folder & file structure", "8. Implemented features in detail", "9. Key code components",
           "10. Database design & API", "11. Application workflow", "12. Testing methodology & verified results",
           "13. Results: logs, alerts, summaries, agent answers, screenshots", "14. Installation & running",
           "15. Assumptions", "16. Use of AI tools", "17. Challenges & how they were resolved",
           "18. Demo videos", "19. Conclusion & future improvements", "20. Requirement checklist"]
    s += [P(t, ParagraphStyle("toc", parent=BODY, spaceAfter=1)) for t in toc]
    s.append(PageBreak())

    # ---------------- 1
    s += head("1. Project overview", H1)
    s.append(P("This project is a working prototype of an AI agent for a <b>docked security drone</b> that patrols a "
               "fixed property every day. The agent processes drone <b>telemetry</b> (GPS, altitude, battery) and "
               "<b>video frames</b> in real time. It recognises objects and activities, <b>tracks them across "
               "frames</b> so it knows that \"the blue Ford F-150 entered twice today\", raises <b>rule-based "
               "security and safety alerts</b> (\"person loitering at the main gate, 00:01\"), <b>indexes every frame"
               "</b> for later search, and answers the owner's questions through an <b>analyst agent</b>."))
    s.append(P("The prototype runs fully offline on a laptop: no API key, no GPU, no model download. An LLM "
               "(OpenAI, Anthropic or a local Ollama model) and a vision-language model (BLIP + CLIP) are optional "
               "plug-ins behind stable interfaces. It ships with a CLI, a REST API, a live web dashboard, "
               "109 automated tests and a scalability benchmark."))
    s.append(table([
        ["Headline result", "Value (verified)"],
        ["Demo day", "54 frames over 24 h: 47 detections, 22 tracked entities, exactly the 11 expected alerts "
                     "(3 critical), no false positives"],
        ["Throughput", f"{bench['pipeline']['frames_per_s']:,.0f} frames/s on 50,000 frames "
                       f"(p95 {bench['pipeline']['latency_ms_p95']} ms per frame including the database write)"],
        ["Tests", "109 passed (Python 3.11 fresh install, incl. VLM adapters); 108 + 1 skipped on core install"],
        ["Bonus features", "One-sentence video summary; follow-up Q&A with conversational memory"],
    ], [0.28, 0.72]))

    # ---------------- 2
    s += head("2. Problem statement & objectives", H1)
    s.append(P("A drone produces far more footage than a person can review. The brief asks for a prototype that:"))
    s += bullets(["processes simulated drone telemetry and video frames;",
                  "analyses video content to identify objects or events (vehicles, people) and logs them with "
                  "context;",
                  "generates real-time security/safety alerts from predefined rules;",
                  "includes a cross-domain element: frame-by-frame indexing in a database or search tool."])
    s.append(P("<b>My objectives</b> on top of this were: (1) alerts that are explainable and free of false "
               "positives on routine activity; (2) one pipeline for simulated and real video; (3) an agent whose "
               "answers are grounded in indexed evidence; (4) graceful degradation when LLMs are unavailable; "
               "(5) a demo that can be set up in five minutes."))

    # ---------------- 3
    s += head("3. Requirements extracted from the brief", H1)
    s.append(table([
        ["#", "Requirement (brief)", "Implementation"],
        ["1", "Short feature spec: value to property owners + 2-3 key requirements", "Section 4, docs/FEATURE_SPEC.md"],
        ["2", "Architecture for telemetry & video (pipeline, storage, alerts); use AI to suggest/validate",
         "Section 6, docs/ARCHITECTURE.md, 4 Graphviz diagrams"],
        ["3a", "Prototype in a language of choice", "Python package dsa/ (~5,600 lines)"],
        ["3b", "Simulate frames as text (\"Frame 1: Blue truck at gate\") + telemetry (\"Time: 00:01, Location: Gate\")",
         "JSON scenario + the exact TXT format of the brief; telemetry simulator"],
        ["3c", "Use AI to generate at least one component", "Alert rules, lexicon, agent prompt, NL rule compiler (Sec. 16)"],
        ["4", "Frame-by-frame indexing (database with timestamps)", "SQLite + FTS5 + TF-IDF hybrid search"],
        ["5", "QA test cases (\"truck logged correctly\", \"alert at midnight\")", "109 pytest tests incl. these exact cases"],
        ["Out", "Logs / alerts / indexed frames queryable by time or object", "Sections 8 and 13"],
        ["Sub", "Code repo with VLM scripts, LangChain agent, context mgmt, tests", "dsa/perception/vlm.py, agent/llm_agent.py, context/"],
        ["Sub", "README, design artifacts, testing docs, PDF report, voiceover videos",
         "All included; videos: recording script in docs/DEMO_SCRIPT.md"],
        ["Bonus", "Video summarisation; follow-up questions", "dsa summary; dsa chat / POST /api/ask"],
    ], [0.07, 0.5, 0.43]))

    # ---------------- 4
    s += head("4. Feature specification", H1)
    s.append(P("<b>Value proposition:</b> the agent turns a patrol drone from a camera into a security analyst that "
               "never sleeps. It <b>enhances security with automated 24/7 monitoring</b>, cuts response time with "
               "immediate, context-aware alerts, and gives owners a searchable memory of their property."))
    s.append(table([
        ["Key requirement", "Acceptance criteria"],
        ["R1 Real-time detection & contextual logging",
         "Every frame is processed on arrival; objects are logged with time, zone and identity; repeat visits are "
         "linked (\"entered 2 times today\"); p95 latency below 50 ms."],
        ["R2 Rule-based security & safety alerts",
         "Configurable rules (zone, time window, dwell, repeat count, telemetry) with severity and cooldown. "
         "Loitering at the gate at 00:01 alerts; the same behaviour at 14:00 does not; known vehicles do not alert."],
        ["R3 Queryable frame index",
         "Every frame stored with timestamp, detections and telemetry; queries by time and object (\"show all truck "
         "events\"), keyword, semantic and hybrid search."],
    ], [0.32, 0.68]))

    # ---------------- 5
    s += head("5. Technologies & tool choices", H1)
    s.append(table([
        ["Technology", "Used for", "Why this choice"],
        ["Python 3.10+", "Everything", "Best AI/CV ecosystem; matches the brief's suggestion"],
        ["Pydantic v2", "All data models, rule schema, API bodies, LLM outputs",
         "Validation at every boundary; an LLM can only return schema-valid data"],
        ["SQLite + FTS5", "Frame index", "Zero setup, single file, ACID, B-tree indexes + BM25 full-text; ports to Postgres"],
        ["scikit-learn TF-IDF", "Semantic search", "Offline, millisecond queries; char n-grams tolerate \"F150\" vs \"F-150\""],
        ["LangChain (core)", "Tool-calling agent", "Provider-agnostic (OpenAI/Anthropic/Ollama) bind_tools API; "
                                                  "core only, avoiding fast-changing agent wrappers"],
        ["BLIP", "Captioning real frames", "Generative: writes the open-ended descriptions the pipeline consumes"],
        ["CLIP", "Zero-shot tags", "Discriminative: confirms security classes (fence climbing, smoke) captions may miss"],
        ["OpenCV", "Video decoding, motion keyframes", "Fast, ubiquitous; motion gating reduces VLM calls"],
        ["FastAPI + SSE", "REST API, live dashboard", "Typed endpoints, OpenAPI docs, simple real-time streaming"],
        ["YAML", "Rules, property map", "Readable/editable by security staff, validated on load"],
        ["pytest, ruff", "Testing, linting", "Standard, fast"],
        ["Graphviz", "Design diagrams", "Diagrams as code, versioned with the repo"],
    ], [0.2, 0.3, 0.5]))
    s.append(P("<b>Why CLIP <i>and</i> BLIP?</b> The question \"CLIP vs BLIP?\" assumes one model. They solve "
               "different problems. BLIP generates text, which is exactly the interface my pipeline uses (Section 6), "
               "so BLIP is the captioner. CLIP cannot caption, but scoring an image against a fixed list of critical "
               "prompts is cheap and reliable, so its top tags are appended to the caption to improve recall on "
               "safety-critical classes. Both run on CPU. A larger VLM (LLaVA, Qwen-VL, GPT-4o or Claude vision) "
               "can replace BLIP behind the same <font face='%s'>Captioner</font> protocol." % MONO))
    s.append(P("<b>Why this agent design?</b> Alert decisions must be fast, reproducible and explainable, so they "
               "are deterministic rules, not LLM judgements. The LLM is used where language flexibility matters "
               "(questions, unusual captions, writing rules from English). It is grounded by tools over the index "
               "and by a bounded hierarchical context, and it always has an offline fallback."))

    # ---------------- 6
    s.append(PageBreak())
    s += head("6. Architecture", H1)
    s.append(P("Five layers communicate only through typed models: <b>Inputs</b> (scenario loaders, telemetry "
               "simulator, video) -> <b>Perception</b> (zone resolver, frame analyzer, VLM) -> <b>Context &amp; "
               "reasoning</b> (entity tracker, alert engine, context memory) -> <b>Storage</b> (SQLite frame "
               "index + search) -> <b>Interfaces</b> (agent, API/dashboard, CLI, alert sinks)."))
    s.append(img(DOCS / "diagrams" / "architecture.png", 0.62, max_h=17.5 * cm,
                 caption="Figure 1 - System architecture (docs/diagrams/architecture.svg)"))
    s += head("Design decisions", H2)
    s += bullets([
        "<b>D1 - Text is the contract between perception and reasoning.</b> The brief simulates frames as text; in "
        "production a VLM produces the same kind of text. Tracker, rules, index and agent are therefore identical "
        "for simulated and real video.",
        "<b>D2 - Deterministic core, LLM at the edges.</b> Sub-millisecond, explainable alerts; LLM outputs are "
        "schema-validated with offline fallbacks.",
        "<b>D3 - Declarative YAML rules</b> (<i>when</i> = all, <i>any_of</i> = one) with severity, cooldown and "
        "recommendation; validated on load; can be written from plain English.",
        "<b>D4 - Attribute-based tracking</b> provides memory across frames: entries per day, visits, dwell time.",
        "<b>D5 - SQLite + FTS5 index</b> with hybrid BM25 + TF-IDF search (Reciprocal Rank Fusion).",
        "<b>D6 - Hierarchical context</b> for the LLM: alerts, entity facts, hourly digest, recent events, under a "
        "character budget, so the agent reasons over the whole video with a bounded prompt.",
        "<b>D7 - Motion-gated keyframes</b>: only frames that changed are captioned by the VLM.",
    ])
    s.append(P("<b>How AI validated the architecture:</b> the design was proposed with an AI assistant, then "
               "validated empirically. The golden scenario exercises every path, and the benchmark confirmed the "
               "agent is three orders of magnitude faster than needed, which moved optimisation effort to VLM "
               "keyframe selection."))

    # ---------------- 7
    s += head("7. Folder & file structure", H1)
    s.append(table([
        ["Path", "Purpose"],
        ["config/alert_rules.yaml", "11 security/safety rules (AI-drafted, reviewed, tested)"],
        ["config/property.yaml", "Zones (centre/radius/aliases/restricted), geofence, altitude limit, known vehicles"],
        ["data/scenarios/day_scenario.json", "24 h golden scenario: 54 frames, 11 scripted incidents"],
        ["data/scenarios/assignment_sample.txt", "The brief's exact text-frame format"],
        ["dsa/models.py", "Pydantic models: Telemetry, Frame, SensorPacket, Detection, Alert, LogEvent"],
        ["dsa/property.py", "GPS -> local metres -> zone; geofence; zone aliases in text"],
        ["dsa/simulation/", "Scenario loaders, telemetry simulator (battery/heading/speed), random generator"],
        ["dsa/perception/", "text_parser (offline), llm_parser, vlm (BLIP/CLIP), video (keyframes), lexicon"],
        ["dsa/tracking/tracker.py", "Entity re-identification, entries, visits, dwell"],
        ["dsa/alerts/", "rules.py (schema), engine.py (evaluation + cooldown), nl_rules.py (English -> rule)"],
        ["dsa/indexing/", "store.py (SQLite schema, queries, FTS5), search.py (TF-IDF semantic, RRF hybrid)"],
        ["dsa/context/manager.py", "Hierarchical context memory for the LLM"],
        ["dsa/agent/", "tools, offline agent, LangChain agent, summarizer, recommender"],
        ["dsa/pipeline.py", "Per-frame orchestration and output sinks"],
        ["dsa/api/", "FastAPI server and single-file dashboard (SSE live feed, map, chat, search)"],
        ["dsa/cli.py, runtime.py, benchmark.py", "CLI commands, wiring, scalability benchmark"],
        ["tests/", "109 tests across 10 files"],
        ["scripts/", "Synthetic video generator, offline VLM smoke test, this report builder"],
        ["docs/", "Spec, architecture, testing, AI tools, demo script, diagrams, screenshots, saved results"],
    ], [0.36, 0.64]))

    # ---------------- 8
    s += head("8. Implemented features in detail", H1)
    feats = [
        ("Telemetry processing", "GPS is converted to local metres with an equirectangular projection (cm-accurate "
         "over a property) and resolved to the nearest zone, or to the perimeter band inside the boundary polygon. "
         "Point-in-polygon decides geofence status. Telemetry rules check battery, altitude (vs the configured "
         "maximum) and geofence on every sample."),
        ("Simulated feed", "Scenarios come as JSON or as the brief's TXT lines. The telemetry simulator places the "
         "drone over each frame's zone with jitter, computes heading and speed, drains the battery 1.2 %/min in flight "
         "and recharges it 2.5 %/min when docked (gap > 10 min). Per-frame overrides script anomalies. A random "
         "generator produces arbitrarily large multi-day scenarios for scale tests."),
        ("Frame analysis", "A rule-based information-extraction parser: a single leftmost-longest regex finds "
         "mentions (make+model, distinctive models, ~90 nouns). Back-modifiers give colour and count; forward "
         "context gives clothing (\"in dark hoodie\") and vehicle cues (\"headlights off\"). The most security-"
         "relevant action wins (tamper > climb > loiter > enter...). Zone names are masked so \"parking lot\" is not "
         "read as <i>park</i>. Negated and empty scenes yield nothing. An LLM analyzer with the same output schema "
         "is optional."),
        ("Tracking & context", "Entities get stable ids (VEH-002). Matching is attribute-compatible, with a "
         "look-back window set by how distinctive the detection is. Generic detections are refined (\"blue truck\" "
         "-> \"Blue Ford F-150\"). The tracker maintains entries per day (deduplicated), exits, visits, zones and "
         "dwell time."),
        ("Alerts", "11 YAML rules: night loitering (any_of: explicit loiter or dwell >= 60 s), perimeter breach, "
         "tampering, restricted zone after hours, unknown vehicle at night, vehicle idling >= 5 min, repeat vehicle "
         "entry, smoke/fire, low battery, geofence breach, altitude violation. Per-(rule, entity) cooldown prevents "
         "alert storms. Each alert carries evidence and a recommended action."),
        ("Frame index", "Structured queries combine time range, time-of-day windows across midnight, object, "
         "category, colour, make/model, zone, action, entity and alert flag. FTS5 keyword search is injection-safe "
         "with synonym expansion. TF-IDF semantic search and RRF hybrid search are also available."),
        ("Analyst agent", "Nine tools over the index. LLM mode: LangChain tool-calling loop with hierarchical "
         "context and session history. Offline mode: intent router with slot filling and pronoun resolution. Both "
         "cite frame ids. An LLM failure falls back automatically."),
        ("Summaries & recommendations (bonus)", "A one-sentence summary of the whole video, plus a detailed report "
         "(incidents, entities, timeline by period, drone health). Prioritised recommendations come from rule "
         "actions and cross-alert patterns (night hot-spots, an intruder across zones, battery health)."),
        ("Natural-language rules", "\"Alert me if anyone is near the warehouse after 10pm\" becomes a validated "
         "rule: person, warehouse, 22:00-06:00. The offline compiler is the default; an LLM compiler with the "
         "schema as structured output is optional."),
        ("Real video", "OpenCV samples at 1 fps and keeps frames whose changed-pixel ratio exceeds a threshold, "
         "plus a heartbeat. BLIP captions each keyframe and CLIP tags are optional. Keyframe images are saved and "
         "linked from the index."),
        ("Interfaces", "15 CLI commands; REST API with OpenAPI docs; a dashboard with SSE live replay, a property map "
         "with the drone's position and flashing alert zones, an alert panel, agent chat and a search panel; a live "
         "/api/ingest endpoint for a real drone gateway."),
    ]
    s.append(table([["Feature", "How it works"]] + [[a, b] for a, b in feats], [0.22, 0.78]))

    # ---------------- 9
    s += head("9. Key code components", H1)
    s.append(P("The per-frame orchestration (dsa/pipeline.py, simplified):"))
    s.append(code('''def process(self, packet):
    tel = packet.telemetry.model_copy(update={"zone": ..., "inside_geofence": ...})  # GPS -> zone
    alerts = self.engine.evaluate_telemetry(tel, frame.frame_id)    # battery / altitude / geofence
    detections = self.analyzer.analyze(frame, tel.zone)               # text | LLM | VLM caption
    for det in detections:
        upd = self.tracker.update(det, frame.ts, frame.frame_id)      # entity id, entries, dwell
        logs.append(self._log_line(det, upd, frame.ts, frame.frame_id))   # contextual log line
        alerts += self.engine.evaluate_detection(Observation(det, upd, frame.ts, frame.frame_id))
    self.index.add_result(result)                                     # one SQLite transaction
    self.context.observe(result)                                      # hierarchical memory
    for sink in self.sinks: sink(result)                              # console, JSONL, SSE'''))
    s.append(P("A rule (config/alert_rules.yaml): all <i>when</i> conditions must hold, and at least one "
               "<i>any_of</i> block:"))
    s.append(code('''- id: night_loitering
  severity: high
  when: {categories: [person], zones: [main_gate, perimeter_fence, driveway],
         time_window: {start: "22:00", end: "05:00"}}
  any_of:
    - actions: [loiter]
    - min_dwell_seconds: 60
  message: "{label} loitering at {zone}, {time}."
  cooldown_minutes: 15'''))
    s.append(P("The LangChain tool loop (dsa/agent/llm_agent.py):"))
    s.append(code('''system = SystemMessage(SYSTEM_PROMPT.format(property=..., context=self.context_fn(question)))
messages = [system, *history[-12:], HumanMessage(question)]
for _ in range(self.max_steps):
    ai = self.model.invoke(messages)                    # model = chat_model.bind_tools(tools)
    messages.append(ai)
    if not ai.tool_calls:
        return ai.content                               # grounded answer
    for call in ai.tool_calls:                          # search_frames, entity_report, list_alerts, ...
        messages.append(ToolMessage(tool.invoke(call["args"]), tool_call_id=call["id"]))'''))
    s.append(P("Time-of-day queries that wrap midnight (dsa/indexing/store.py):"))
    s.append(code('''where.append("(f.tod >= ? AND f.tod <= ?)" if a <= b else "(f.tod >= ? OR f.tod <= ?)")'''))

    # ---------------- 10
    s.append(KeepTogether(head("10. Database design & API", H1)[1:] +
                          [img(DOCS / "diagrams" / "data_model.png", 0.62, caption="Figure 2 - Frame index schema")]))
    s.append(P("Indexes: frames(ts), frames(tod), frames(zone), detections(object_type, ts), (category, ts), "
               "(entity_id, ts), (zone, ts), alerts(severity_rank, ts). FTS5 stays in sync through insert and "
               "delete triggers. Detection filters use an EXISTS sub-query, so \"blue\", \"truck\" and \"garage\" "
               "must hold for the same object."))
    s.append(table([
        ["Endpoint", "Purpose"],
        ["GET /api/stream?scenario=&speed=", "Replay a scenario live as Server-Sent Events (one event per frame)"],
        ["POST /api/ingest", "Push one live frame (+ optional telemetry); returns detections and alerts"],
        ["POST /api/run", "Process a scenario instantly"],
        ["GET /api/frames?object=&color=&zone=&from=&to=&text=", "Structured frame query"],
        ["GET /api/search?q=&mode=hybrid|semantic|keyword", "Free-text search"],
        ["GET /api/alerts, /api/entities, /api/entities/{id}", "Alerts, entities, entity history"],
        ["GET /api/summary?detailed=, /api/recommendations", "Summaries and actions"],
        ["POST /api/ask {question, session_id}", "Agent Q&A with follow-ups"],
        ["GET /api/context?q=", "Exact context the LLM would receive (transparency)"],
        ["GET /api/rules, POST /api/rules/suggest", "Rules; English -> rule"],
        ["GET /api/health, /api/stats, /api/telemetry, /api/property", "Status, statistics, map data"],
    ], [0.45, 0.55]))

    # ---------------- 11
    s += head("11. Application workflow", H1)
    s.append(img(DOCS / "diagrams" / "frame_pipeline.png", 0.5, max_h=15 * cm,
                 caption="Figure 3 - Per-frame processing flow"))
    s.append(img(DOCS / "diagrams" / "agent_flow.png", 0.62, max_h=12 * cm,
                 caption="Figure 4 - Agent question-answering flow (LLM with offline fallback)"))

    # ---------------- 12
    s += head("12. Testing methodology & verified results", H1)
    s.append(P("Testing is layered: unit tests per layer; a <b>golden end-to-end scenario</b> that asserts the "
               "exact list of (time, rule) alerts, so false positives fail the build as surely as misses; the brief's "
               "examples as acceptance tests; dynamic inputs (live ingest, random scenarios, paraphrased and "
               "follow-up questions); failure handling (LLM outage, broken sink, invalid rules, path traversal, FTS "
               "injection); and a scalability benchmark."))
    s.append(table([
        ["Test file", "#", "Highlights"],
        ["test_perception", "13", "truck logged correctly; clothing/roles/groups; \"parking lot\" is not a verb; "
                                  "negation; hazards; LLM analyzer + fallback"],
        ["test_property_and_simulation", "10", "zone round trip; geofence; TXT format; telemetry anomalies; generator"],
        ["test_tracking", "8", "F-150 enters twice; dedup; refinement; dwell; people not merged"],
        ["test_alerts", "16", "alert at midnight (00:01, dwell 65 s); none at 14:00; breach/tamper/smoke critical; "
                              "known vs unknown vehicle; cooldown; telemetry; NL rules"],
        ["test_indexing", "10", "show all truck events = 9; time-of-day wrap; same-detection filters; FTS injection; "
                                "semantic and hybrid"],
        ["test_pipeline", "9", "expected log and alert lines verbatim; exact 11-alert set; TXT feed; sinks"],
        ["test_agent", "27", "intents; summary; follow-ups (\"When did it leave?\" -> 14:10); LangChain loop with "
                             "scripted model; LLM outage fallback; tool schemas"],
        ["test_api", "10", "endpoints; live ingest raises breach alert; SSE stream; path traversal blocked"],
        ["test_video_and_scale", "5", "keyframes; video -> captions -> index -> alert; 3k-frame benchmark"],
        ["test_vlm_optional", "1", "BLIP + CLIP adapters on real transformers (tiny random models)"],
    ], [0.27, 0.05, 0.68]))
    s.append(P(f"<b>Result:</b> {n_passed.strip('= ')} on Python 3.11 (fresh virtual environment with "
               "requirements-dev + requirements-vlm, torch 2.15, transformers 5.24); 108 passed + 1 skipped on the "
               "core install with Python 3.13; ruff lint clean. Full list: docs/results/test_report.txt."))
    s += head("Scalability test (50,000 frames, 14 days, one CPU core)", H2)
    q = bench["query_latency_ms_median"]
    s.append(table([
        ["Metric", "Value"],
        ["Pipeline throughput", f"{bench['pipeline']['frames_per_s']:,.0f} frames/s; mean "
                                f"{bench['pipeline']['latency_ms_mean']} ms, p95 {bench['pipeline']['latency_ms_p95']} ms"],
        ["Index size", f"{bench['index']['frames']:,} frames, {bench['index']['detections']:,} detections, "
                       f"{bench['index']['entities']:,} entities, {bench['index']['alerts']:,} alerts, "
                       f"{bench['db_size_mb']} MB"],
        ["All truck frames / people at night", f"{q['structured: all truck frames']} ms / "
                                              f"{q['structured: people at night (time-of-day wrap)']} ms"],
        ["FTS5 / semantic / hybrid", f"{q['fts5 keyword']} ms / {q['semantic (tf-idf) query']} ms / "
                                     f"{q['hybrid (rrf)']} ms (TF-IDF build {q['semantic index build (one-off)']/1000:.1f} s once)"],
        ["Agent question / summary", f"{q['agent question (offline)']} ms / {q['one-sentence summary']} ms"],
    ], [0.35, 0.65]))
    s.append(P("At about one analysed keyframe per second (86k a day), the agent is never the bottleneck; VLM "
               "captioning is. This is why keyframe gating exists."))
    s += head("Not verified (stated honestly)", H2)
    s += bullets(["Live calls to OpenAI/Anthropic/Ollama: no key or server was available. The LangChain loop was "
                  "verified with a scripted chat model, provider tool-schema conversion, and the offline fallback.",
                  "Caption quality of pretrained BLIP/CLIP on real footage: Hugging Face downloads were blocked in "
                  "the development sandbox. The adapter code and the full <i>dsa video</i> command were run with "
                  "tiny random models on a synthetic clip (12 of 20 sampled frames kept as keyframes)."])

    # ---------------- 13
    s.append(PageBreak())
    s += head("13. Results", H1)
    s.append(P("Logs and alerts from <font face='%s'>python -m dsa run</font> (excerpt; full output in "
               "docs/results/sample_run_output.txt). The brief's samples appear verbatim: <i>Blue Ford F-150 spotted "
               "at Garage, 12:00</i> and <i>Person ... loitering at Main Gate, 00:01</i>." % MONO))
    lines = [ln for ln in run_out.splitlines() if ln.strip()]
    pick = [ln for ln in lines if any(k in ln for k in ("00:01:25", "02:30:15", "02:31:20", "07:45:10", "12:00:00",
                                                         "14:10:40", "17:20:00", "19:01", "19:40:00", "22:51:30"))]
    s.append(code("\n".join(pick)))
    s.append(P("Indexed frames, queryable by object (<i>dsa query --object truck</i>) and time:"))
    s.append(img(DOCS / "screenshots" / "frame_index_truck_query.png", 0.95,
                 caption="Figure 5 - Frame index: \"show all truck events\""))
    s.append(img(DOCS / "screenshots" / "frame_index_semantic_search.png", 0.95,
                 caption="Figure 6 - Hybrid search: \"someone jumping over the fence at night\" finds fence-climbing "
                         "frames with no shared keywords"))
    s += head("Video summary (bonus) and detailed context summary", H2)
    s.append(code(summary_txt, max_lines=34))
    s += head("Agent answers, including follow-ups and recommendations", H2)
    s.append(code(convo, max_lines=70))
    s.append(img(DOCS / "screenshots" / "dashboard_live_replay.png", 0.95,
                 caption="Figure 7 - Live replay: SSE feed, drone position on the property map, alerts as they fire"))
    s.append(img(DOCS / "screenshots" / "agent_chat.png", 0.6,
                 caption="Figure 8 - Agent chat in the dashboard with evidence frames and tool trace"))

    # ---------------- 14
    s += head("14. Installation & running", H1)
    s.append(code('''# prerequisites: Python 3.10+, git
git clone <repo-url> drone-security-agent && cd drone-security-agent
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\\Scripts\\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env                                        # optional; defaults run offline

python -m dsa demo                                          # full demo in the terminal
python -m dsa run | alerts | query --object truck | summary | chat
python -m dsa serve                                         # http://127.0.0.1:8000  (API docs: /docs)
python -m pytest                                            # tests
python -m dsa benchmark --frames 50000 --days 14            # scalability

# optional extras
pip install -r requirements-llm.txt   # then DSA_LLM_PROVIDER=openai|anthropic|ollama in .env
pip install -r requirements-vlm.txt   # then: python -m dsa video --input clip.mp4 --zone main_gate --clip'''))
    s.append(P("The README has a troubleshooting table (Python version, venv activation on Windows, empty index, "
               "port in use, missing extras, database locked)."))

    # ---------------- 15
    s += head("15. Assumptions", H1)
    s += bullets([
        "<b>Dataset:</b> the brief allows simulated frames; I wrote a 24 h golden scenario that mixes routine scenes "
        "with every alert type, plus a generator for scale. For real video, suggested sources are VIRAT, UCF-Crime "
        "or CC0 aerial clips.",
        "<b>VLM:</b> BLIP-base for captions + CLIP ViT-B/32 for tags, chosen as small, CPU-friendly models; "
        "configurable via DSA_VLM_MODEL.",
        "<b>LLM:</b> any tool-calling chat model; defaults gpt-4o-mini / Claude Sonnet / llama3.1 (configurable).",
        "One property per index; zones are circles plus a perimeter band; timestamps in local property time.",
        "An <i>entry</i> is an explicit enter action (presence alone would count parked cars on every patrol).",
        "Known resident/staff vehicles are listed in property.yaml and exempt from unknown-vehicle rules.",
        "Each analysed frame is paired with the nearest telemetry sample.",
    ])

    # ---------------- 16
    s += head("16. Use of AI tools", H1)
    s.append(P("The project was built with <b>Claude</b> (Anthropic) as an agentic coding assistant that could read "
               "the brief, write files, run commands and tests, and look at screenshots. Examples: Claude extracted "
               "the requirement checklist from the PDF; proposed the architecture; generated the alert rule set, the "
               "perception lexicon and the LangChain agent prompt; wrote the code and 109 tests; and drafted the "
               "documentation and Graphviz diagrams."))
    s.append(P("<b>AI-generated components</b> (as the brief requires): config/alert_rules.yaml (drafted from a "
               "prompt describing the property and threats, then tuned), dsa/perception/lexicon.py, the agent "
               "system prompt and tool descriptions, and the natural-language rule compiler."))
    s.append(P("<b>Verification over trust:</b> running the AI-written code immediately exposed seven real defects "
               "(Section 17), each fixed at the root and locked in with a test. <i>Candidate: add your own prompts "
               "and decisions to docs/AI_TOOLS.md and here.</i>"))
    s.append(P("<b>Learning approach (novice areas):</b> SQLite FTS5 (external-content tables, triggers, BM25), "
               "Reciprocal Rank Fusion, LangChain tool calling and BLIP/CLIP APIs were learned by asking for minimal "
               "examples, then verifying them with tests."))

    # ---------------- 17
    s += head("17. Challenges & how they were resolved", H1)
    s.append(table([
        ["Challenge", "Resolution"],
        ["False geofence alerts on every main-gate frame (zone too close to the boundary + jitter)",
         "Moved the zone inward; the golden test asserts the exact alert list"],
        ["\"parking lot\" parsed as the action park", "Mask zone names before verb matching; regression test"],
        ["A guard and a man in a grey jacket merged into one person", "Described people must share an attribute"],
        ["Vehicle cues treated as clothing split one car into two entities (duplicate alert)",
         "Clothing logic applies to persons only"],
        ["Loitering needs time, but frames are snapshots", "Tracker computes dwell from consecutive sightings"],
        ["Repeated alerts for the same intruder", "Per-(rule, entity) cooldown"],
        ["Time windows across midnight (22:00-05:00)", "Wrap-aware matching in rules, SQL and question parsing"],
        ["YAML parses unquoted 06:00:00 as an integer", "Quoted serialisation + integer-tolerant parsing"],
        ["The video command wiped the index if BLIP was missing", "Load models before resetting anything"],
        ["Python 3.12-only f-strings", "Rewritten; suite re-run in a fresh Python 3.11 venv"],
        ["No internet access to model hubs in the sandbox",
         "Tiny random BLIP/CLIP models built locally to verify the real code path; limitation documented"],
        ["Unbounded LLM context on long runs", "Hierarchical context memory with a character budget"],
    ], [0.5, 0.5]))

    # ---------------- 18
    s += head("18. Demo videos", H1)
    s.append(P("Screen recordings with voiceover, one per goal (recording plan: docs/DEMO_SCRIPT.md):"))
    s.append(table([["Video", "Link"]] + [[k, v] for k, v in VIDEO_LINKS.items()], [0.55, 0.45]))

    # ---------------- 19
    s += head("19. Conclusion & future improvements", H1)
    s.append(P("The prototype meets every requirement of the brief and both bonus features. It is tested (109 "
               "tests, exact alert expectations), fast (~4k frames/s), and works offline with optional LLM and VLM "
               "upgrades. The central idea, text as the contract between perception and reasoning, lets the same "
               "tracker, rules, index and agent serve both the simulated feed and real video."))
    s.append(P("With more time I would:"))
    s += bullets([
        "Use a stronger VLM (Qwen2-VL, LLaVA-OneVision, GPT-4o or Claude vision) only on motion keyframes or frames "
        "flagged by a cheap detector (YOLO), keeping cost proportional to activity.",
        "Re-identify with licence-plate OCR and appearance embeddings (CLIP/ReID) instead of attributes only.",
        "Add video summarisation over clips (temporal captioning) and highlight reels of alert frames.",
        "Move to Postgres + pgvector for incremental neural embeddings and multi-drone, multi-property tenancy.",
        "Ingest live RTSP/MAVLink, add alert delivery (SMS/push/Slack) and operator acknowledgement workflows.",
        "Evaluate the parser on a labelled caption corpus; learn rule thresholds from operator feedback on alerts.",
        "Use active patrol planning: the agent re-tasks the drone to hot-spots (e.g. the fence at night).",
    ])

    # ---------------- 20
    s += head("20. Requirement checklist", H1)
    s.append(table([
        ["Requirement", "Status", "Evidence"],
        ["Feature spec (value + 2-3 requirements)", "Done", "Sec. 4, docs/FEATURE_SPEC.md"],
        ["Architecture (pipeline, storage, alerts), AI-assisted", "Done", "Sec. 6, 4 diagrams"],
        ["Prototype in Python", "Done", "dsa/"],
        ["Simulated text frames + telemetry", "Done", "JSON + brief TXT format, simulator"],
        ["AI-generated component", "Done", "Rules, lexicon, prompt, NL rule compiler"],
        ["Frame-by-frame indexing", "Done", "SQLite/FTS5 + hybrid search"],
        ["QA test cases", "Done", "109 tests incl. brief's examples"],
        ["Logs / alerts / queryable frames (sample output)", "Done", "Sec. 13 (verbatim matches)"],
        ["VLM scripts", "Done*", "BLIP/CLIP + keyframes; *pretrained weights not run in sandbox"],
        ["LangChain agent code", "Done*", "Tool loop tested with scripted model; *no live provider key"],
        ["Context management", "Done", "Tracker + hierarchical context memory"],
        ["README with setup, design decisions, AI tools", "Done", "README.md"],
        ["Design artifacts", "Done", "docs/diagrams (PNG/SVG/DOT)"],
        ["Testing documentation", "Done", "docs/TESTING.md, docs/results"],
        ["PDF report", "Done", "This document"],
        ["Bonus: video summary", "Done", "dsa summary"],
        ["Bonus: follow-up questions", "Done", "dsa chat, /api/ask"],
        ["Videos with voiceover", "Candidate", "Record per docs/DEMO_SCRIPT.md; add links to Sec. 18"],
        ["Private GitHub repo + add assignments@flytbase.com", "Candidate", "Steps in docs/SUBMISSION.md"],
    ], [0.45, 0.13, 0.42]))
    return s


def main() -> None:
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=2 * cm, title="Drone Security Analyst Agent - Report",
                            author=CANDIDATE, subject="FlytBase AI Engineer Assignment")
    doc.build(build(), onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
