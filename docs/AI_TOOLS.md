# How AI tools were used

The assignment asks candidates to use AI-assisted tools and to document their impact. This project was built with
**Claude (Anthropic) working as an agentic coding assistant**. It ran in a Linux workspace where it could read the
brief, write files, run commands and tests, inspect output and screenshots, and iterate.

> **Candidate note:** personalise this section before submitting. Add the prompts *you* gave, the decisions *you*
> changed or pushed back on, and anything you rewrote by hand. Evaluators value an honest account of how the tool
> was steered.

## Workflow

| Stage | What the AI did | Human-style review / correction that followed |
|---|---|---|
| Understanding the brief | Extracted every requirement from the PDF (spec, architecture, prototype, AI component, indexing, QA, bonus, submission items) into a checklist | The checklist drives the final verification table in the report |
| Architecture | Proposed the 5-layer pipeline. Argued for "text as the contract between perception and reasoning", a deterministic core with LLMs at the edges, SQLite + FTS5, and hierarchical context | Validated by building it and testing each layer separately |
| Code generation | Wrote all modules, the CLI, the API and the dashboard | Each module was smoke-tested before moving on |
| **AI-generated components** | 1) the **alert rule set** (`config/alert_rules.yaml`), 2) the **perception lexicon** (nouns, colours, makes/models, verb mappings), 3) the **LangChain agent system prompt and tool descriptions**, 4) the **natural-language → rule compiler**, 5) the **scenario timeline** with scripted incidents | Rule thresholds tuned against the golden scenario. Lexicon trimmed of ambiguous aliases ("drive", "parking", "city"). |
| Test generation | Wrote 109 tests, including the brief's own examples | Failing tests were treated as real bugs (below) |
| Debugging | Ran the pipeline, read the logs and fixed the root causes | |
| Documentation | Drafted README, spec, architecture, testing docs, diagrams (Graphviz) and this report | Facts in the docs come from saved outputs in `docs/results/` |

## Bugs the AI introduced, and how testing caught them
These are worth mentioning in an interview: they show why the AI's output was verified rather than trusted.

1. **Main-gate frames were resolved as "outside the property".** The gate zone sat 4 m from the boundary, and the
   simulator's position jitter pushed the drone outside, which created a false geofence alert on every gate frame.
   Found from the alert list on the first end-to-end run; fixed by moving the zone inward.
2. **"parking lot" was parsed as the action *park*.** The silver Honda City was marked "parked" while two people
   walked to it. Fixed by masking zone names before verb matching, and kept as a regression test.
3. **A security guard and a man in a grey jacket were merged into one person.** Role and clothing never
   "conflicted". Fixed: two described people must share at least one attribute.
4. **Vehicle cues were treated as clothing.** "headlights off" vs "engine running" split one black sedan into two
   entities, which raised a duplicate "unknown vehicle" alert. Fixed by applying clothing logic to persons only.
5. **The video command wiped the index before discovering BLIP was not installed.** Fixed by loading models before
   resetting anything.
6. **A YAML pitfall in generated rules.** An unquoted `06:00:00` is a sexagesimal *integer* in YAML 1.1. Time windows
   are now serialised as quoted strings, and the integer forms are parsed correctly. Covered by a round-trip test.
7. **Python 3.12-only f-strings** (nested quotes) in the CLI would have crashed on 3.10/3.11. Caught by review and by
   running the suite in a fresh Python 3.11 venv.

## Impact on the workflow
* **Speed.** Specification, architecture, ~5,600 lines of Python, a dashboard, 109 tests (~1,100 lines), docs and diagrams were produced in a
  single working session. By hand this would take several days.
* **Breadth.** Tackling unfamiliar areas (SQLite FTS5 triggers, Reciprocal Rank Fusion, SSE streaming, BLIP/CLIP
  APIs in transformers 5.x) cost minutes instead of hours of reading docs.
* **Quality came from the loop, not the first draft.** Every component was run and tested immediately. Seven real
  defects were found and fixed this way.
* **Where the human matters.** Choosing what *not* to delegate to an LLM (alert decisions), defining the acceptance
  scenario, and deciding what to report honestly as unverified (live LLM calls, real VLM weights).

## For novices: what was new and how it was learned
* **FTS5 / full-text indexing.** The external-content table + trigger pattern and the BM25 ranking function were
  learned by asking the assistant for a minimal example, then testing injection safety.
* **LangChain tool calling.** Learned via `bind_tools` / `ToolMessage` on `langchain-core` directly, to avoid
  version churn in higher-level agent APIs. Tested with a scripted fake model.
* **VLMs.** BLIP (generative captioning) vs CLIP (zero-shot similarity) was compared with the assistant; both were
  used for their strengths.
