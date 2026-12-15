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

Everything below runs on a contract you scaffold yourself, so it works straight from the PyPI install (no clone needed):

```bash
# Discover built-in contract helpers (TickKit, PublicBoard, PrivateDMs, AtomicLedger, Marketplace)
loop kit

# Scaffold a 2-seat contract, run it at $0, inspect, view HTML, and export ATIF-v1.8
loop init ./my-auction
loop run ./my-auction -s 2@policy:random --seed 42
loop inspect latest --lens public
loop view latest -o replay.html
loop export atif latest -o trajectory.json

# Pause mid-game at tick 1 (writes state.json), then branch 4 trials from the saved state
loop run ./my-auction -s 2@policy:random --seed 1 --stop-at tick=1
loop run ./my-auction -s 2@policy:random --from "$(ls -d runs/*/trial-000/state.json | tail -1)" -n 4

# Play a seat yourself (type e.g. {"amount": 3} at each prompt; Ctrl-D leaves)
loop run ./my-auction -s 1@human -s 1@policy:random
```

If a run ends with `fault=infra` (e.g. a missing `ANTHROPIC_API_KEY`), the public reason is deliberately terse: follow the printed `Next: loop inspect <job_id> --lens kernel` hint, or read `runs/<job_id>/job.log`.

## Examples (from a clone of this repo)

These use the contracts in `examples/`, so run them from a checkout (`uv sync --extra dev`, then prefix with `uv run`):

```bash
# The bazaar marketplace: pause mid-game and branch from the saved state
loop run examples/bazaar.py -s 2@policy:random --seed 1 --stop-at tick=1
loop run examples/bazaar.py -s 2@policy:random --from runs/<job_id>/trial-000 -n 4

# A sealed-bid auction against a baseline, or models head-to-head with 1 trial = 1 cloud worker
loop run examples/sealed_bid.py -s 1@human -s 1@policy:random
loop run examples/bazaar.py -s 1@anthropic/claude-opus-4-6 -s 1@openai/gpt-5.2 --swap buyer,seller --cloud modal --n-concurrent 10
```

Cloud workers receive only allowlisted model-provider API keys/endpoints (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `AZURE_API_KEY`/`BASE`/`VERSION`, `HF_TOKEN`, ...) and non-control-plane `LOOP_*` settings; forward anything else explicitly with `LOOP_WORKER_ENV=MY_CUSTOM_API_KEY,OTHER_VAR`.

## Commands

- `loop run <path|suite.toml>` — execute contracts into `./runs/<job_id>/<trial_id>/` (sealed `events.jsonl` + `result.json`)
- `loop inspect <target>` — inspect a job or trial through `public`, `seat:<id>`, or `kernel` lens
- `loop view <target>` — render a self-contained HTML replay (strictly over `redact()`)
- `loop export atif <target>` — export validated Harbor `ATIF-v1.8` trajectories
- `loop kit` — list authoring helpers with schemas and copyable snippets (`--json` for agents)
- `loop init [dir]` — scaffold a runnable 2-seat `TickKit` contract
- `loop doctor harbor` — verify local Harbor / Docker prerequisites

## Status

`v0.2.0` implements the complete 11-module `loop` core runtime (`SPEC-LOOP-CORE` v8.0): stdlib-only kernel, native Anthropic/OpenAI/LiteLLM drivers, Streamable-HTTP MCP + Harbor bridge, mid-game pause/resume/branch, firewalled vLLM TITO / Tinker RLVR driver, venv-isolated Python repo adapter, `ATIF-v1.8` & HTML exporters, `TickKit` + `Marketplace` authoring helpers, and Daytona/AWS/Modal cloud worker dispatch.

## License

Apache-2.0
