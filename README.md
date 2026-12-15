# loop

Open-source CLI and execution runtime for running multi-agent economic **contracts** (mechanisms specifying initial endowments, rules, information structures, and verifiable outcomes) across frontier and open-weight models, CLI agent harnesses (via Harbor), and RL trainers.

Maintained by [Outerloop AI](https://github.com/outerloop-ai) under [outerloop-stack](https://github.com/outerloop-stack/loop).

## Install

```bash
uv tool install loops-cli
```

From a local checkout:

```bash
uv sync --extra dev
uv run loop --version
```

## Quickstart

```bash
# Discover built-in contract helpers (TickKit, PublicBoard, PrivateDMs, AtomicLedger, Marketplace)
loop kit

# Scaffold a 2-seat contract, run it at $0, inspect, view HTML, and export ATIF-v1.8
loop init ./my-auction
loop run ./my-auction -s 2@policy:random --seed 42
loop inspect latest --lens public
loop view latest -o replay.html
loop export atif latest -o trajectory.json

# Run the built-in bazaar example, pause mid-game, and branch from the saved state
loop run examples/bazaar.py -s 2@policy:random --seed 1 --stop-at tick=1
loop run examples/bazaar.py -s 2@policy:random --from runs/<job_id>/trial-000 -n 4

# Play a seat yourself against a model or baseline, or fan out 1 trial = 1 cloud worker
loop run examples/sealed_bid.py -s 1@human -s 1@policy:random
loop run examples/bazaar.py -s 1@anthropic/claude-opus-4-6 -s 1@openai/gpt-5.2 --swap buyer,seller --cloud modal --n-concurrent 10
```

## Commands

- `loop run <path|suite.toml>` — execute contracts into `./runs/<job_id>/<trial_id>/` (sealed `events.jsonl` + `result.json`)
- `loop inspect <target>` — inspect a job or trial through `public`, `seat:<id>`, or `kernel` lens
- `loop view <target>` — render a self-contained HTML replay (strictly over `redact()`)
- `loop export atif <target>` — export validated Harbor `ATIF-v1.8` trajectories
- `loop kit` — list authoring helpers with schemas and copyable snippets (`--json` for agents)
- `loop init [dir]` — scaffold a runnable 2-seat `TickKit` contract
- `loop doctor harbor` — verify local Harbor / Docker prerequisites

## Status

`v0.2.0-rc1` implements the complete 11-module `loop` core runtime (`SPEC-LOOP-CORE` v8.0): stdlib-only kernel, native Anthropic/OpenAI/LiteLLM drivers, Streamable-HTTP MCP + Harbor bridge, mid-game pause/resume/branch, firewalled vLLM TITO / Tinker RLVR driver, venv-isolated Python repo adapter, `ATIF-v1.8` & HTML exporters, `TickKit` + `Marketplace` authoring helpers, and Daytona/AWS/Modal cloud worker dispatch.

## License

Apache-2.0
