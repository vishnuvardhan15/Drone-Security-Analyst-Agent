"""Command-line interface: `python -m dsa <command>` (or `dsa <command>` once installed).

Run `python -m dsa --help` for the list of commands.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

from .config import get_settings

# ----------------------------------------------------------------- colours
_USE_COLOR = sys.stdout.isatty() and os.getenv("NO_COLOR") is None
_C = {"critical": "\033[1;97;41m", "high": "\033[1;91m", "medium": "\033[93m", "low": "\033[96m",
      "info": "\033[37m", "dim": "\033[2m", "bold": "\033[1m", "green": "\033[92m", "entry": "\033[92m",
      "exit": "\033[95m", "reset": "\033[0m"}


def c(text: str, style: str) -> str:
    return f"{_C[style]}{text}{_C['reset']}" if _USE_COLOR and style in _C else text


def _print_result(r) -> None:
    for e in r.logs:
        if e.kind == "alert":
            continue
        style = {"entry": "entry", "exit": "exit"}.get(e.kind, "info")
        print(f"{c(e.ts.strftime('%H:%M:%S'), 'dim')}  {c('LOG  ', style)} {e.message}")
    for a in r.alerts:
        tag = c(f"ALERT {a.severity.value.upper():<8}", a.severity.value)
        print(f"{c(a.ts.strftime('%H:%M:%S'), 'dim')}  {tag} {a.message}")


def _runtime(args, reset: bool = False):
    from .runtime import Runtime

    overrides = {"db_path": getattr(args, "db", None)}
    if getattr(args, "analyzer", None):
        overrides["analyzer"] = args.analyzer
    if getattr(args, "llm", None):
        overrides["llm_provider"] = args.llm
    return Runtime.create(get_settings(**overrides), reset=reset)


def _rel(path) -> str:
    try:
        return os.path.relpath(path)
    except ValueError:  # different drive on Windows
        return str(path)


def _emit(data, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))


# ---------------------------------------------------------------- commands
def cmd_run(args) -> int:
    rt = _runtime(args, reset=True)
    day = date.fromisoformat(args.date) if args.date else None
    scenario = args.scenario or rt.settings.scenario_path
    print(c(f"Drone Security Analyst Agent | scenario: {_rel(scenario)} | analyzer: {rt.pipeline.analyzer.name} | "
            f"agent: {rt.backend}", "bold"))
    print(c(f"Index: {_rel(rt.settings.db_path)}  Audit log: {_rel(rt.settings.log_dir / 'events.jsonl')}\n", "dim"))
    stats = rt.run_scenario(scenario, day=day, realtime=args.realtime, speed=args.speed,
                            on_result=None if args.quiet else _print_result)
    s = stats.summary()
    print(c(f"\nProcessed {s['frames']} frames -> {s['detections']} detections, {s['alerts']} alerts in "
            f"{s['elapsed_s']}s ({s['frames_per_s']} frames/s, mean latency {s['latency_ms_mean']} ms)", "green"))
    print(c("Summary: ", "bold") + rt.agent.summary())
    return 0


def cmd_demo(args) -> int:
    args.realtime = args.realtime if hasattr(args, "realtime") else False
    args.scenario, args.date, args.quiet = None, None, False
    cmd_run(args)
    rt = _runtime(args)
    questions = [
        "What objects were in the video?",
        "Show all truck events",
        "How many times did the blue F150 enter today?",
        "When did it leave?",
        "Any alerts at night?",
        "What do you recommend?",
    ]
    for q in questions:
        print(c(f"\n> {q}", "bold"))
        print(rt.agent.ask(q, session_id="demo").text)
    return 0


def cmd_query(args) -> int:
    from .agent.tools import AnalystTools

    rt = _runtime(args)
    tools = AnalystTools(rt.pipeline.index, rt.pipeline.map)
    frames = tools.search_frames(object_type=args.object, category=args.category, color=args.color, make=args.make,
                                 model=args.model, zone=args.zone, action=args.action, entity_id=args.entity,
                                 time_from=args.time_from, time_to=args.time_to, text=args.text,
                                 only_alerts=args.alerts_only, limit=args.limit)
    if args.json:
        _emit(frames, True)
        return 0
    print(c(f"{len(frames)} frame(s)", "bold"))
    for f in frames:
        objs = ", ".join(f["objects"]) or "-"
        flag = c(" [ALERT]", "high") if f["alerts"] else ""
        print(f"  #{f['frame_id']:<5} {f['time']}  {f['zone']:<16} {f['description']}{flag}\n"
              f"         {c('objects: ' + objs, 'dim')}")
    return 0


def cmd_search(args) -> int:
    from .indexing import hybrid_search, semantic_search

    rt = _runtime(args)
    idx = rt.pipeline.index
    if args.mode == "keyword":
        frames = idx.search_text(args.text, limit=args.limit, mode="or")
    elif args.mode == "semantic":
        frames = semantic_search(idx, args.text, limit=args.limit)
    else:
        frames = hybrid_search(idx, args.text, limit=args.limit)
    if args.json:
        _emit(frames, True)
        return 0
    print(c(f"{args.mode} search: '{args.text}' -> {len(frames)} result(s)", "bold"))
    for f in frames:
        score = f.get("score")
        score_txt = c(f"score={score:.4f}", "dim") if score is not None else ""
        print(f"  #{f['frame_id']:<5} {f['ts'][11:16]}  {rt.pipeline.map.display(f['zone']):<16} "
              f"{f['description']}  {score_txt}")
    return 0


def cmd_alerts(args) -> int:
    from .agent.tools import AnalystTools

    rt = _runtime(args)
    alerts = AnalystTools(rt.pipeline.index, rt.pipeline.map).list_alerts(
        min_severity=args.min_severity, time_from=args.time_from, time_to=args.time_to, limit=args.limit)
    if args.json:
        _emit(alerts, True)
        return 0
    print(c(f"{len(alerts)} alert(s)", "bold"))
    for a in alerts:
        sev = c(f"{a['severity'].upper():<8}", a["severity"])
        meta = c(f"(frame #{a['frame_id']}, rule {a['rule']})", "dim")
        print(f"  {a['time']}  {sev} {a['message']}  {meta}")
    return 0


def cmd_entities(args) -> int:
    from .agent.tools import AnalystTools

    rt = _runtime(args)
    groups = AnalystTools(rt.pipeline.index, rt.pipeline.map).list_objects(args.category)
    if args.json:
        _emit(groups, True)
        return 0
    for cat, items in groups.items():
        print(c(f"{cat.upper()} ({len(items)})", "bold"))
        for e in items:
            extra = f", entered {e['entries']}x" if e["entries"] else ""
            print(f"  {e['entity_id']}  {e['label']:<34} {e['sightings']:>3} sighting(s) "
                  f"{e['first_seen']}-{e['last_seen']}{extra}")
    return 0


def cmd_summary(args) -> int:
    rt = _runtime(args)
    print(rt.agent.summary(detailed=args.detailed))
    return 0


def cmd_recommend(args) -> int:
    rt = _runtime(args)
    recs = rt.agent.recommendations()
    if args.json:
        _emit(recs, True)
        return 0
    for r in recs:
        prio = c(f"P{r['priority']}", "bold")
        print(f"{prio} {r['action']}\n    {c('why: ' + r['reason'], 'dim')}")
    return 0


def cmd_ask(args) -> int:
    rt = _runtime(args)
    ans = rt.agent.ask(" ".join(args.question))
    if args.json:
        _emit(ans.to_dict(), True)
        return 0
    print(ans.text)
    print(c(f"\n[mode={ans.mode} intent={ans.intent} tools={','.join(ans.tool_calls) or '-'}]", "dim"))
    return 0


def cmd_chat(args) -> int:
    rt = _runtime(args)
    print(c(f"Drone Security Analyst Agent ({rt.backend}). Type 'help' for examples, 'exit' to quit.", "bold"))
    print(c("Summary: ", "bold") + rt.agent.summary())
    while True:
        try:
            q = input(c("\nyou> ", "green")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in ("exit", "quit", ":q"):
            return 0
        if not q:
            continue
        ans = rt.agent.ask(q, session_id="cli")
        print(c("agent> ", "bold") + ans.text)


def cmd_simulate(args) -> int:
    from .simulation import generate_scenario, scenario_to_dict

    start = date.fromisoformat(args.date) if args.date else date.today()
    sc = generate_scenario(n_frames=args.frames, days=args.days, start=start, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scenario_to_dict(sc), indent=1), encoding="utf-8")
    print(f"Wrote {len(sc)} frames over {args.days} day(s) to {out}")
    return 0


def cmd_video(args) -> int:
    from .perception.video import KeyframeStats, video_to_packets

    if not Path(args.input).is_file():
        raise FileNotFoundError(f"Video not found: {args.input}")
    # Load the models BEFORE touching the index, so a missing dependency never wipes existing data.
    from .perception.vlm import BlipCaptioner, ClipTagger

    print("Loading BLIP (first run downloads ~1 GB of weights)...")
    captioner = BlipCaptioner(get_settings().vlm_model)
    tagger = ClipTagger() if args.clip else None
    rt = _runtime(args, reset=not args.append)
    from .perception.vlm import VLMFrameAnalyzer

    describe = VLMFrameAnalyzer(captioner, rt.pipeline.analyzer, tagger).describe
    start = datetime.fromisoformat(args.start) if args.start else datetime.now().replace(microsecond=0)
    stats = KeyframeStats()
    out_dir = Path(args.out_dir) if args.out_dir else rt.settings.log_dir / "keyframes"
    t0 = time.perf_counter()
    packets = video_to_packets(args.input, describe, rt.pipeline.map, start, zone=args.zone, out_dir=out_dir,
                               stats=stats, sample_fps=args.sample_fps, motion_threshold=args.threshold,
                               max_gap_s=args.max_gap, max_frames=args.max_frames)
    for p in packets:
        print(f"{c(p.frame.source, 'dim')}  caption: {p.frame.description}")
    rt.pipeline.run(packets, on_result=_print_result)
    print(c(f"\nVideo: {stats.duration_s:.1f}s @ {stats.fps:.1f} fps | sampled {stats.sampled} | keyframes "
            f"{stats.kept} ({stats.reduction:.0%} fewer VLM calls) | {time.perf_counter() - t0:.1f}s total", "green"))
    print(c("Summary: ", "bold") + rt.agent.summary())
    return 0


def cmd_rules(args) -> int:
    from .alerts import RuleSet, load_rules, rules_to_yaml
    from .alerts.nl_rules import compile_rule
    from .property import PropertyMap

    settings = get_settings()
    if args.action == "list":
        for r in load_rules(settings.rules_path):
            sev = c(f"{r.severity.value.upper():<8}", r.severity.value)
        print(f"{sev} {r.id:<28} {r.description}")
        return 0
    if args.action == "validate":
        rules = load_rules(settings.rules_path)
        print(c(f"OK: {len(rules)} valid rules in {settings.rules_path}", "green"))
        return 0
    # suggest
    from .llm import build_chat_model

    text = " ".join(args.text or [])
    rule = compile_rule(text, PropertyMap.load(settings.property_path), build_chat_model(settings))
    print(rules_to_yaml([rule]))
    if args.save:
        import yaml

        data = yaml.safe_load(settings.rules_path.read_text(encoding="utf-8")) or {"rules": []}
        data["rules"] = [r for r in data["rules"] if r["id"] != rule.id] + [
            rule.model_dump(mode="json", exclude_none=True)]
        checked = RuleSet.model_validate(data)  # never write an invalid rules file
        settings.rules_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        print(c(f"Saved rule '{rule.id}' ({len(checked.rules)} rules total)", "green"))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    os.environ.setdefault("DSA_DB_PATH", str(args.db) if args.db else os.getenv("DSA_DB_PATH", "data/dsa.db"))
    print(c(f"Dashboard: http://{args.host}:{args.port}   API docs: http://{args.host}:{args.port}/docs", "bold"))
    uvicorn.run("dsa.api.server:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_benchmark(args) -> int:
    from .benchmark import run_benchmark

    report = run_benchmark(n_frames=args.frames, days=args.days, seed=args.seed)
    print(json.dumps(report, indent=2))
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dsa", description="Drone Security Analyst Agent - prototype CLI")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument("--db", help="SQLite index path (default: data/dsa.db or $DSA_DB_PATH)")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="process a scenario (telemetry + frames) through the pipeline")
    r.add_argument("--scenario", help="scenario .json or .txt (default: data/scenarios/day_scenario.json)")
    r.add_argument("--date", help="override scenario date (YYYY-MM-DD)")
    r.add_argument("--realtime", action="store_true", help="replay with real timing (accelerated by --speed)")
    r.add_argument("--speed", type=float, default=600.0, help="replay speed factor for --realtime (default 600x)")
    r.add_argument("--quiet", action="store_true", help="do not print every log line")
    r.add_argument("--analyzer", choices=["text", "llm"], help="frame analyzer (default from DSA_ANALYZER)")
    r.add_argument("--llm", choices=["none", "openai", "anthropic", "ollama"], help="LLM provider override")
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("demo", help="run the demo scenario and ask the agent sample questions")
    d.add_argument("--realtime", action="store_true")
    d.add_argument("--speed", type=float, default=600.0)
    d.add_argument("--llm", choices=["none", "openai", "anthropic", "ollama"])
    d.set_defaults(func=cmd_demo)

    q = sub.add_parser("query", help="structured frame query (e.g. --object truck)")
    q.add_argument("--object", help="object type: truck, car, van, person, dog, smoke ...")
    q.add_argument("--category", choices=["vehicle", "person", "animal", "hazard", "object"])
    q.add_argument("--color")
    q.add_argument("--make")
    q.add_argument("--model")
    q.add_argument("--zone", help="zone id or name, e.g. main_gate or 'main gate'")
    q.add_argument("--action", help="enter, exit, park, loiter, climb, tamper ...")
    q.add_argument("--entity", help="entity id, e.g. VEH-002")
    q.add_argument("--from", dest="time_from", help="time of day HH:MM")
    q.add_argument("--to", dest="time_to", help="time of day HH:MM (may wrap midnight)")
    q.add_argument("--text", help="keywords (FTS5)")
    q.add_argument("--alerts-only", action="store_true")
    q.add_argument("--limit", type=int, default=50)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_query)

    s = sub.add_parser("search", help="free-text search over frames")
    s.add_argument("text")
    s.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_search)

    a = sub.add_parser("alerts", help="list alerts")
    a.add_argument("--min-severity", choices=["info", "low", "medium", "high", "critical"])
    a.add_argument("--from", dest="time_from")
    a.add_argument("--to", dest="time_to")
    a.add_argument("--limit", type=int, default=200)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_alerts)

    e = sub.add_parser("entities", help="list tracked entities")
    e.add_argument("--category", choices=["vehicle", "person", "animal", "hazard", "object"])
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_entities)

    sm = sub.add_parser("summary", help="one-sentence (or --detailed) summary")
    sm.add_argument("--detailed", action="store_true")
    sm.set_defaults(func=cmd_summary)

    rc = sub.add_parser("recommend", help="prioritised security recommendations")
    rc.add_argument("--json", action="store_true")
    rc.set_defaults(func=cmd_recommend)

    ask = sub.add_parser("ask", help="ask the analyst agent one question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--llm", choices=["none", "openai", "anthropic", "ollama"])
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=cmd_ask)

    ch = sub.add_parser("chat", help="interactive chat with follow-up questions")
    ch.add_argument("--llm", choices=["none", "openai", "anthropic", "ollama"])
    ch.set_defaults(func=cmd_chat)

    sim = sub.add_parser("simulate", help="generate a random scenario (for scale tests)")
    sim.add_argument("--frames", type=int, default=500)
    sim.add_argument("--days", type=int, default=1)
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--date")
    sim.add_argument("--out", default="data/scenarios/generated.json")
    sim.set_defaults(func=cmd_simulate)

    v = sub.add_parser("video", help="process a real video file with a VLM (needs requirements-vlm.txt)")
    v.add_argument("--input", required=True)
    v.add_argument("--zone", default="main_gate", help="zone the drone was over while recording")
    v.add_argument("--start", help="ISO timestamp of the first frame (default: now)")
    v.add_argument("--captioner", choices=["blip"], default="blip")
    v.add_argument("--clip", action="store_true", help="add CLIP zero-shot tags to captions")
    v.add_argument("--sample-fps", type=float, default=1.0)
    v.add_argument("--threshold", type=float, default=0.01, help="fraction of changed pixels that makes a keyframe")
    v.add_argument("--max-gap", type=float, default=10.0, help="force a keyframe every N seconds")
    v.add_argument("--max-frames", type=int)
    v.add_argument("--out-dir", help="where to save keyframe images")
    v.add_argument("--append", action="store_true", help="keep existing index contents")
    v.set_defaults(func=cmd_video)

    ru = sub.add_parser("rules", help="list / validate rules or create one from plain English")
    ru.add_argument("action", choices=["list", "validate", "suggest"])
    ru.add_argument("text", nargs="*", help="for 'suggest': e.g. alert me if anyone is at the gate after 10pm")
    ru.add_argument("--save", action="store_true", help="append the suggested rule to the rules file")
    ru.set_defaults(func=cmd_rules)

    sv = sub.add_parser("serve", help="start the REST API + live dashboard")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)

    b = sub.add_parser("benchmark", help="scalability test with generated frames")
    b.add_argument("--frames", type=int, default=20000)
    b.add_argument("--days", type=int, default=7)
    b.add_argument("--seed", type=int, default=42)
    b.set_defaults(func=cmd_benchmark)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
