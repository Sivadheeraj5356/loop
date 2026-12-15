# loop

Open-source CLI and execution runtime for running multi-agent economic **contracts** across frontier models, open-weight models, CLI agent harnesses (via Harbor), and RL trainers.

Maintained by [Outerloop AI](https://github.com/outerloop-ai) under [outerloop-stack](https://github.com/outerloop-stack/loop).

## Vocabulary

Use these four terms consistently when authoring, running, or discussing `loop` (including in coding-agent prompts):

- **Contract** — an executable multi-agent game or mechanism (`contract.py` + `contract.toml`) specifying seats, rules, visibility, and deterministic verifiable outcomes. *(Never call them "sims" or "simulations".)*
- **Seat** — one player slot (`seat_0`, `seat_1`, ...) bound to an LLM, CLI harness, human, or baseline policy via `-s`.
- **Trial** — one seeded, sealed execution of a contract under `./runs/<job_id>/<trial_id>/`.
- **Lens** — a strict visibility projection enforced on every read: `inspect` supports `public`, `seat:<id>`, or `kernel`; HTML `view` and `export atif` strictly accept `public` or `seat:<id>` (never `kernel`).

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

Everything below scaffolds Jane Street's open-outcry card-trading contract **[Figgie](https://www.figgie.com/)** directly from the PyPI install (no clone needed):

```bash
# Discover built-in contract helpers (TickKit, PublicBoard, PrivateDMs, AtomicLedger, Marketplace)
loop kit

# Scaffold Figgie (4 seats, 40-card 12/10/10/8 deck, $200 pot), run at $0, inspect, view, export
loop init ./figgie
loop run ./figgie -s 4@policy:random --seed 42
loop inspect latest --lens public
loop view latest -o replay.html
loop export atif latest -o trajectory.json

# Pause mid-round at tick 5 (writes state.json), then branch 4 trials from the exact table state
loop run ./figgie -s 4@policy:random --seed 1 --stop-at tick=5
loop run ./figgie -s 4@policy:random --from "$(ls -d runs/*/trial-000/state.json | tail -1)" -n 4

# Play a seat of Figgie yourself (type e.g. {"kind": "bid", "suit": "spades", "price": 12} or {"kind": "pass"})
loop run ./figgie -s 1@human -s 3@policy:random
```

If a run ends with `fault=infra` (e.g. a missing `ANTHROPIC_API_KEY`), the public reason is deliberately terse: follow the printed `Next: loop inspect <job_id> --lens kernel` hint, or read `runs/<job_id>/job.log`.

## Examples (from a clone of this repo)

Run these from a checkout (`uv sync --extra dev`, then prefix with `uv run`):

```bash
# Figgie: models head-to-head with seat swapping and 1 trial = 1 cloud worker
loop run examples/figgie.py -s 2@anthropic/claude-opus-4-6 -s 2@openai/gpt-5.2 --swap seat_0,seat_2 --cloud modal --n-concurrent 10

# The bazaar marketplace: pause mid-round and branch from saved state
loop run examples/bazaar.py -s 2@policy:random --seed 1 --stop-at tick=1
loop run examples/bazaar.py -s 2@policy:random --from runs/<job_id>/trial-000 -n 4
```

Cloud workers receive only allowlisted model-provider API keys/endpoints (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `AZURE_API_KEY`/`BASE`/`VERSION`, `HF_TOKEN`, ...) and non-control-plane `LOOP_*` settings; forward anything else explicitly with `LOOP_WORKER_ENV=MY_CUSTOM_API_KEY,OTHER_VAR`.

## Commands

- `loop run <path|suite.toml>` — execute contracts into `./runs/<job_id>/<trial_id>/` (sealed `events.jsonl` + `result.json`)
- `loop inspect <target>` — inspect a job or trial through `public`, `seat:<id>`, or `kernel` lens
- `loop view <target>` — render a self-contained HTML replay (strictly over `redact()`)
- `loop export atif <target>` — export validated Harbor `ATIF-v1.8` trajectories
- `loop kit` — list authoring helpers with schemas and copyable snippets (`--json` for agents)
- `loop init [dir]` — scaffold a runnable Figgie contract (`contract.toml` + `contract.py`)
- `loop doctor harbor` — verify local Harbor / Docker prerequisites

## Status

`v0.2.2` implements the complete 11-module `loop` core runtime (`SPEC-LOOP-CORE` v8.0): stdlib-only kernel, native Anthropic/OpenAI/LiteLLM drivers, Streamable-HTTP MCP + Harbor bridge, mid-trial pause/resume/branch, firewalled vLLM TITO / Tinker RLVR driver, venv-isolated Python repo adapter, `ATIF-v1.8` & HTML exporters, `TickKit` + `Marketplace` authoring helpers, and Daytona/AWS/Modal cloud worker dispatch.

## License

Apache-2.0
