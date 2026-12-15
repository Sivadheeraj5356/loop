"""Read-only views of finished runs: an ATIF-v1.8 export and a zero-dependency HTML replay.

Both read a job (or one trial) strictly through `core.redact()`, so they see exactly what the
lens may see: `kernel` is refused, `seq` is the redacted 0..N-1, and `seats/<id>/` sidecars
are embedded only for the matching `seat:<id>`. Neither ever writes inside `runs/`.
"""

from __future__ import annotations

import html
import importlib.resources
import json
import math
import os
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from loop import __version__
from loop.core import Event, redact, scrub_tokens
from loop.store import EVENTS_FILE, read_events, read_jsonl, read_result, trial_dirs

ATIF_VERSION = "ATIF-v1.8"
SIDECARS = ("trajectory.json", "calls.jsonl", "turns.jsonl", "stdout.log")
STDOUT_TAIL = 2000  # lines of a seat's stdout.log a replay embeds

# ------------------------------------------------ vendored ATIF-v1.8 schema
# Mirrors Harbor's pydantic models (`harbor/models/trajectories/*.py`, all `extra="forbid"`).


def _obj(props: dict[str, Any], *required: str, nullable: bool = False) -> dict[str, Any]:
    return {"type": ["object", "null"] if nullable else "object", "properties": props,
            "required": list(required), "additionalProperties": False}


def _opt(*kinds: str) -> dict[str, Any]:
    return {"type": [*kinds, "null"]}


_EXTRA = _opt("object")
_SOURCE = _obj({"media_type": {"type": "string"}, "path": {"type": "string"},
                "duration_sec": _opt("number")}, "media_type", "path")
_CONTENT = {"anyOf": [{"type": "string"}, {"type": "array", "items": _obj(
    {"type": {"enum": ["text", "image", "audio"]}, "text": _opt("string"),
     "source": {"anyOf": [_SOURCE, {"type": "null"}]}}, "type")}]}
_INTS = {"type": ["array", "null"], "items": {"type": "integer"}}
_SUBAGENT_REF = _obj({"trajectory_id": _opt("string"), "session_id": _opt("string"),
                      "trajectory_path": _opt("string"), "extra": _EXTRA})
_OBSERVATION = _obj({"results": {"type": "array", "items": _obj({
    "source_call_id": _opt("string"), "content": {"anyOf": [_CONTENT, {"type": "null"}]},
    "subagent_trajectory_ref": {"type": ["array", "null"], "items": _SUBAGENT_REF},
    "extra": _EXTRA})}}, "results", nullable=True)
_TOOL_CALL = _obj({"tool_call_id": {"type": "string"}, "function_name": {"type": "string"},
                   "arguments": {"type": "object"}, "extra": _EXTRA},
                  "tool_call_id", "function_name", "arguments")
_METRICS = _obj({"prompt_tokens": _opt("integer"), "completion_tokens": _opt("integer"),
                 "cached_tokens": _opt("integer"), "cost_usd": _opt("number"),
                 "prompt_token_ids": _INTS, "completion_token_ids": _INTS,
                 "logprobs": {"type": ["array", "null"], "items": {"type": "number"}},
                 "extra": _EXTRA}, nullable=True)
_AGENT_ONLY = ("model_name", "reasoning_effort", "reasoning_content", "tool_calls", "metrics")
_STEP = {
    **_obj({"step_id": {"type": "integer", "minimum": 1}, "timestamp": _opt("string"),
            "source": {"enum": ["system", "user", "agent"]}, "model_name": _opt("string"),
            "reasoning_effort": _opt("string", "number"), "message": _CONTENT,
            "reasoning_content": _opt("string"),
            "tool_calls": {"type": ["array", "null"], "items": _TOOL_CALL},
            "observation": _OBSERVATION, "metrics": _METRICS,
            "is_copied_context": _opt("boolean"), "llm_call_count": _opt("integer"),
            "extra": _EXTRA}, "step_id", "source", "message"),
    # Harbor: LLM-only fields exist only on `source: "agent"` steps.
    "if": {"properties": {"source": {"const": "agent"}}},
    "else": {"properties": dict.fromkeys(_AGENT_ONLY, {"type": "null"})},
}
ATIF_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Agent Trajectory Interchange Format (ATIF-v1.8)",
    **_obj({
        "schema_version": {"const": ATIF_VERSION}, "session_id": _opt("string"),
        "trajectory_id": _opt("string"),
        "agent": _obj({"name": {"type": "string"}, "version": {"type": "string"},
                       "model_name": _opt("string"),
                       "tool_definitions": {"type": ["array", "null"],
                                            "items": {"type": "object"}},
                       "extra": _EXTRA}, "name", "version"),
        "steps": {"type": "array", "items": _STEP}, "notes": _opt("string"),
        "final_metrics": _obj({"total_prompt_tokens": _opt("integer"),
                               "total_completion_tokens": _opt("integer"),
                               "total_cached_tokens": _opt("integer"),
                               "total_cost_usd": _opt("number"), "total_steps": _opt("integer"),
                               "extra": _EXTRA}, nullable=True),
        "continued_trajectory_ref": _opt("string"), "extra": _EXTRA,
        "subagent_trajectories": {"type": ["array", "null"], "items": {"$ref": "#"}},
    }, "schema_version", "agent", "steps"),
}


def validate_atif(traj: dict[str, Any]) -> None:
    """Raise `jsonschema.ValidationError` unless `traj` is a strict ATIF-v1.8 trajectory."""
    import jsonschema

    jsonschema.validate(traj, ATIF_SCHEMA, cls=jsonschema.Draft202012Validator)
    ids = [step["step_id"] for step in traj["steps"]]
    if ids != list(range(1, len(ids) + 1)):
        raise jsonschema.ValidationError(f"step_id must run 1..N in order, got {ids}")


# ------------------------------------------------ redacted reads


def _seat_of(lens: str) -> str | None:
    """The one lens gate: `redact()` itself refuses `kernel` and anything malformed."""
    redact((), lens)
    return lens.partition(":")[2] or None


def _scrub(obj: Any) -> Any:
    return json.loads(scrub_tokens(json.dumps(obj)))


def _view(trial_dir: Path, lens: str) -> tuple[list[Event], dict[str, Any] | None]:
    """The trial's events through `lens` and its outcome's public projection (if sealed)."""
    outcome = read_result(trial_dir)
    raw = read_events(trial_dir / EVENTS_FILE) if (trial_dir / EVENTS_FILE).is_file() else []
    events = [Event.from_dict(_scrub(e.to_dict())) for e in redact(raw, lens)]  # kind, data, all
    return events, None if outcome is None else _scrub(outcome.public())


def _sidecars(trial_dir: Path, seat_id: str) -> dict[str, Any]:
    """One seat's own `seats/<seat_id>/` logs, capability URLs scrubbed."""
    out: dict[str, Any] = {}
    seat_dir = trial_dir / "seats" / seat_id
    for name in SIDECARS:
        path = seat_dir / name
        if any(p.is_symlink() for p in (seat_dir.parent, seat_dir, path)):
            raise ValueError(f"refusing symlinked seat log: {path}")
        if path.is_file():
            if name.endswith(".log"):  # plain text lines, never parsed or executed
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                raw: Any = lines[-STDOUT_TAIL:]
            else:
                raw = (read_jsonl(path) if name.endswith(".jsonl")
                       else json.loads(path.read_text(encoding="utf-8")))
            out[name] = _scrub(raw)
    return out


# ------------------------------------------------ ATIF export


def _step(event: Event, seen: set[str]) -> dict[str, Any]:
    step: dict[str, Any] = {
        "step_id": event.seq + 1, "source": "agent" if event.seat else "system",
        "message": f"{event.kind} {json.dumps(event.data, sort_keys=True)}",
        "extra": {"seq": event.seq, "kind": event.kind, "seat": event.seat, "data": event.data},
    }
    if event.ts:
        step["timestamp"] = event.ts
    payload = event.data.get("payload")
    if event.kind == "action" and event.seat and isinstance(payload, dict):
        aid = str(event.data.get("action_id"))
        if aid in seen:  # a retried action repeats its id: ATIF tool_call_ids must be unique
            aid = f"{aid}:{event.seq}"
        seen.add(aid)
        step["tool_calls"] = [{"tool_call_id": aid,
                               "function_name": str(event.data.get("name")),
                               "arguments": payload}]
    return step


def export_trial_atif(trial_dir: Path, lens: str = "public") -> dict[str, Any]:
    """One trial as a validated ATIF-v1.8 trajectory seen through `lens`."""
    seat_id, trial_dir = _seat_of(lens), Path(trial_dir)
    events, outcome = _view(trial_dir, lens)
    extra: dict[str, Any] = {"lens": lens}
    seen: set[str] = set()
    if seat_id is not None:
        extra["seat_sidecars"] = _sidecars(trial_dir, seat_id)
    traj = {"schema_version": ATIF_VERSION, "session_id": trial_dir.name,
            "agent": {"name": "loop", "version": __version__},
            "steps": [_step(e, seen) for e in events],
            "final_metrics": {"total_steps": len(events), "extra": {"outcome": outcome}},
            "extra": extra}
    validate_atif(traj)
    return traj


def export_atif(target: Path, lens: str = "public") -> dict[str, Any]:
    """Every trial of a job (or the one trial at `target`) as ATIF-v1.8 through `lens`."""
    _seat_of(lens)
    job_id, dirs = trial_dirs(Path(target))
    return {"schema_version": ATIF_VERSION, "job_id": job_id, "lens": lens,
            "trajectories": [export_trial_atif(d, lens) for d in dirs]}


# ------------------------------------------------ HTML replay (`loop view`)


def _viewer_template() -> str:
    res = importlib.resources.files("loop").joinpath("viewer.html")
    return res.read_text(encoding="utf-8") if res.is_file() else (
        Path(__file__).with_name("viewer.html").read_text(encoding="utf-8"))


def _inert_json(obj: Any) -> str:
    """JSON safe inside a `<script>` block: no `<`, `>` or `&` survives to end or open a tag."""
    text = json.dumps(obj, sort_keys=True, allow_nan=False)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_html(target: Path, lens: str = "public") -> str:
    """A self-contained HTML replay of a job (or one trial) through `lens`; writes nothing."""
    seat_id = _seat_of(lens)
    job_id, dirs = trial_dirs(Path(target))
    trials = []
    for trial_dir in dirs:
        events, outcome = _view(trial_dir, lens)
        entry: dict[str, Any] = {
            "trial_id": trial_dir.name, "outcome": outcome, "events": [
                {"seq": e.seq, "kind": e.kind, "seat": e.seat, "ts": e.ts, "data": e.data,
                 "private": e.vis != "public"} for e in events]}
        if seat_id is not None:
            entry["sidecars"] = _sidecars(trial_dir, seat_id)
        trials.append(entry)
    page = _viewer_template()
    fill = {"JOB": html.escape(job_id), "LENS": html.escape(lens), "COUNT": str(len(trials)),
            "VERSION": html.escape(__version__),
            "DATA": _inert_json({"job_id": job_id, "lens": lens, "trials": trials})}
    # One pass: a value (a job dir named `__LOOP_DATA__`) is never itself scanned for tokens.
    return re.sub(r"__LOOP_(JOB|LENS|COUNT|VERSION|DATA)__", lambda m: fill[m[1]], page)


# ------------------------------------------------ terminal formatting (human + AI)

_ANSI = {"dim": "\x1b[2m", "bold": "\x1b[1m", "cyan": "\x1b[36m", "green": "\x1b[32m",
         "yellow": "\x1b[33m", "red": "\x1b[31m", "reset": "\x1b[0m"}


def use_color() -> bool:
    import sys

    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _paint(text: str, style: str, color: bool) -> str:
    return f"{_ANSI[style]}{text}{_ANSI['reset']}" if color and style in _ANSI else text


_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")
_NAMED = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def clean(text: Any) -> str:
    """`text` with every control character (ANSI/OSC escapes, newlines, C1) made visible, so
    untrusted event text can neither forge terminal lines nor drive the terminal."""
    return _CONTROL.sub(lambda m: _NAMED.get(m[0], f"\\x{ord(m[0]):02x}"), str(text))


def _short(val: Any, limit: int = 64) -> str:
    if isinstance(val, bool) or val is None:
        return str(val).lower()
    if isinstance(val, float):
        return f"{val:.4g}"
    if isinstance(val, int):
        return str(val)
    raw = val if isinstance(val, str) else json.dumps(val, sort_keys=True, separators=(",", ":"))
    raw = clean(raw)
    return raw if len(raw) <= limit else raw[:limit - 3] + "..."


def format_event_line(kind: str, data: dict[str, Any], *, seat: str | None = None,
                      seq: int | None = None, prefix: str = "", color: bool | None = None) -> str:
    """Format one event cleanly for human or AI terminal reading (no noisy raw JSON wall)."""
    c = use_color() if color is None else color
    kind, seat, prefix = clean(kind), None if seat is None else clean(seat), clean(prefix)
    head = f"[{prefix}] " if prefix else (f"  {seq:>4} " if seq is not None else "  ")
    if kind == "tick":
        awaiting = data.get("awaiting")
        extra = f" · awaiting {len(awaiting)}" if isinstance(awaiting, list) else ""
        return _paint(f"{head}── tick {data.get('tick', '?')}{extra} ──", "dim", c)
    tone = ("red" if "error" in kind or "fault" in kind
            else "yellow" if "reject" in kind or "collapse" in kind
            else "green" if any(w in kind for w in ("trade", "settle", "end", "win", "deal"))
            else "cyan")
    who = f"{seat} " if seat else ""
    pairs = " ".join(f"{clean(k)}={_short(v)}" for k, v in data.items()
                     if not (k == "seat" and v == seat))
    return f"{head}{_paint(kind, tone, c)} {_paint(who, 'bold', c)}{pairs}".rstrip()


def format_metrics_lines(metrics: dict[str, Any], *, color: bool | None = None) -> list[str]:
    """Render trial metrics as compact aligned rows (3 columns per line)."""
    if not metrics:
        return []
    c = use_color() if color is None else color
    items = [f"{clean(k)}={_short(v, 28)}" for k, v in sorted(metrics.items())]
    width = min(max(len(x) for x in items) + 2, 34)
    rows = ["  " + "".join(cell.ljust(width) for cell in items[i:i + 3]).rstrip()
            for i in range(0, len(items), 3)]
    return [_paint("  metrics:", "bold", c), *rows]


def format_calls_lines(calls: dict[str, list[dict[str, Any]]], *, color: bool = False) -> list[str]:
    """Render per-seat LLM call totals plus compact turn digests."""
    lines: list[str] = []
    for seat_id, rows in sorted(calls.items()):
        pt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        ct = sum(int(r.get("completion_tokens") or 0) for r in rows)
        cached = sum(int(r.get("cached_tokens") or 0) for r in rows)
        pct = f" ({round(100 * cached / pt)}% cached)" if pt and cached else ""
        tok = f" · {pt} in{pct}, {ct} out" if (pt or ct) else ""
        seat_id = clean(seat_id)
        lines.append(_paint(f"  {seat_id}: {len(rows)} model call(s){tok}", "bold", color))
        for idx, row in enumerate(rows[:12], 1):
            note = row.get("reasoning") or row.get("thinking") or row.get("text") or ""
            first = str(note).strip().splitlines()[0] if str(note).strip() else ""
            snippet = f" — {_short(first, 72)}" if first else ""
            line = f"    #{idx} {clean(row.get('model', ''))}{snippet}".rstrip()
            lines.append(_paint(line, "dim", color))
        if len(rows) > 12:
            tail = f"    ... +{len(rows) - 12} more in seats/{seat_id}/calls.jsonl"
            lines.append(_paint(tail, "dim", color))
    return lines


def summarize_trial(view: dict[str, Any]) -> dict[str, Any]:
    """Compact machine-readable trial digest for AI agents (`loop inspect --summary --json`)."""
    r = view["result"] or {"status": "unsealed", "fault": None, "reason": "", "metrics": {}}
    counts = Counter(e["kind"] for e in view["events"])
    calls_summary = {
        seat: {"calls": len(rows),
               "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in rows),
               "completion_tokens": sum(int(c.get("completion_tokens") or 0) for c in rows),
               "cached_tokens": sum(int(c.get("cached_tokens") or 0) for c in rows)}
        for seat, rows in view["calls"].items()}
    return {"trial_id": view["trial_id"], "status": r.get("status"), "fault": r.get("fault"),
            "reason": r.get("reason") or "", "metrics": r.get("metrics") or {},
            "total_events": len(view["events"]), "ticks": counts.get("tick", 0),
            "event_counts": dict(sorted(counts.items())), "calls": calls_summary}


def aggregate_metrics(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-numeric-metric mean, sample std, min, max and n over the completed trials.

    Takes `summarize_trial` digests or `trial_view` dicts (a raw trial's metrics live in its
    `result`).
    """
    def metrics_of(t: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        r = t["result"] if "result" in t else t
        return (r or {}).get("status"), (r or {}).get("metrics") or {}
    cols: dict[str, list[float]] = {}
    for status, metrics in map(metrics_of, trials):
        for k, v in (metrics.items() if status == "completed" else ()):
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
                cols.setdefault(k, []).append(float(v))
    stats = {k: {"mean": statistics.fmean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
                 "min": min(xs), "max": max(xs), "n": len(xs)} for k, xs in sorted(cols.items())}
    done = sum(metrics_of(t)[0] == "completed" for t in trials)
    return {"trials": len(trials), "completed": done, "metrics": stats}


def format_aggregate_lines(agg: dict[str, Any]) -> list[str]:
    """The `aggregate (N trials):` block of `loop inspect --summary`."""
    lines = [f"aggregate ({agg['trials']} trials, {agg['completed']} completed):"]
    lines += [f"  {clean(k)}: mean={_short(m['mean'])} std={_short(m['std'])} "
              f"min={_short(m['min'])} max={_short(m['max'])} n={m['n']}"
              for k, m in agg["metrics"].items()]
    return lines


def render_inspect_text(trials: list[dict[str, Any]], lens: str, *, summary: bool = False,
                        raw: bool = False, color: bool | None = None) -> list[str]:
    """Render `loop inspect` human-readable output (preserving exact line-0 status contract)."""
    c = use_color() if color is None else color
    lines: list[str] = []
    for t in trials:
        r = t["result"] or {"status": "unsealed"}
        head = clean(f"{t['trial_id']}: {r['status']} ({lens} lens) "
                     f"{r.get('reason') or ''}").rstrip()
        lines.append(head)
        lines.extend(format_metrics_lines(r.get("metrics") or {}, color=c))
        if summary:
            counts = Counter(e["kind"] for e in t["events"])
            lines.append("  events: " + ", ".join(f"{clean(k)}={v}"
                                                 for k, v in sorted(counts.items())))
        elif raw:
            lines.extend(f"  {e['seq']:>4} {clean(e['kind'])} "
                         f"{json.dumps(e['data'], sort_keys=True)}" for e in t["events"])
        else:
            lines.extend(format_event_line(e["kind"], e["data"], seat=e.get("seat"),
                                           seq=e["seq"], color=c) for e in t["events"])
        lines.extend(format_calls_lines(t["calls"], color=c))
    if summary and len(trials) > 1:
        lines.extend(format_aggregate_lines(aggregate_metrics(trials)))
    return lines


def write_out(text: str, output: Path | None, *sealed: Path) -> None:
    """Print an export, or write it to `output`: never inside any `sealed` run directory."""
    if output is None:
        print(text)
        return
    here, real = Path(os.path.abspath(output)), output.resolve()
    if any(real.is_relative_to(s.resolve()) or any(  # samefile: case-insensitive disks, links
            p.exists() and s.exists() and os.path.samefile(p, s)
            for p in (here, *here.parents, *real.parents)) for s in sealed):
        raise ValueError(f"refusing to write {output} inside sealed runs directory")
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(text + "\n")
        os.replace(tmp, output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def open_html_view(run: Path, lens: str, output: Path | None, *sealed: Path) -> Path:
    """Write a trial/job HTML replay outside sealed `runs/` and open it in the default browser."""
    import webbrowser

    dest = output or Path(tempfile.gettempdir()) / f"loop-view-{run.name}.html"
    write_out(render_html(run, lens), dest, *sealed)
    webbrowser.open(dest.resolve().as_uri())
    return dest
