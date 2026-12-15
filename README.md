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

`loop init` ships **three starter contracts** directly inside the PyPI package (no clone needed), covering the three multi-agent archetypes:

| Template (`-t`) | Archetype | Contract | `loop.kit` primitives shown |
|---|---|---|---|
| `figgie` *(default)* | **1 vs Many** *(free-for-all)* | **[Figgie](https://www.figgie.com/)** — Jane Street open-outcry card trading (4 or 5 seats, `$350` bank, `$200` pot, `$1–$99` quotes) | `TickKit`, `AtomicLedger`, private hands (`vis=(seat,)`), multi-round carryover |
| `sabotage` | **Many vs Many** *(team vs team)* | **Sabotage** — 3 Loyalists vs 2 Saboteurs hidden-team social deduction (5 seats, best of 5 missions) | `PublicBoard` debate, secret Saboteur `PrivateDMs`, secret faction dealing |
| `outpost` | **Many vs World** *(team vs contract)* | **Outpost** — 4 crew surviving escalating hazards with split private sensors & shared spare parts | Asymmetric `vis=(seat,)` sensors, `PublicBoard`, `PrivateDMs`, `AtomicLedger` |

```bash
# Discover built-in contract helpers (TickKit, PublicBoard, PrivateDMs, AtomicLedger, Marketplace)
loop kit

# 1 vs Many — scaffold Jane Street Figgie, run at $0, inspect, open interactive HTML replay
loop init ./figgie
loop run ./figgie -s 4@policy:random --seed 42
loop inspect latest --lens public --summary
loop view latest --open
loop export atif latest -o trajectory.json

# Run with your Claude Code subscription (no API key needed; verify with `loop doctor claude`)
loop doctor claude
loop run ./figgie -s 1@claude-code:haiku -s 3@policy:random --seed 42
loop view latest --lens seat:seat_0 --open

# Many vs Many — 3 Loyalists vs 2 Saboteurs (compare public lens vs a Saboteur seat lens!)
loop init ./sabotage -t sabotage
loop run ./sabotage -s 5@policy:random --seed 7
loop inspect latest --lens public

# Many vs World — 4 Crew surviving escalating Outpost hazards
loop init ./outpost -t outpost
loop run ./outpost -s 4@policy:random --seed 7
loop inspect latest --lens public

# Pause mid-trial at tick 5 (writes state.json), then branch 4 trials from the exact table state
loop run ./figgie -s 4@policy:random --seed 1 --stop-at tick=5
loop run ./figgie -s 4@policy:random --from "$(ls -d runs/*/trial-000/state.json | tail -1)" -n 4

# Play a seat of Figgie yourself (e.g. {"kind": "bid", "suit": "spades", "price": 12} or {"kind": "pass"})
loop run ./figgie -s 1@human -s 3@policy:random
```

Scripted seats (`-s py=<mod>:<fn>`) are async callables: `async def seat(seat_id, port, rng): ...` (observe via `port.observe`, act via `port.act`; return when the contract ends).

If a run ends with `fault=infra` (e.g. a missing `ANTHROPIC_API_KEY`), the public reason is deliberately terse: follow the printed `Next: loop inspect <job_id> --lens kernel` hint, or read `runs/<job_id>/job.log`.

## Examples (from a clone of this repo)

Run these from a checkout (`uv sync --extra dev`, then prefix with `uv run`):

```bash
# Figgie (1 vs many): models head-to-head with seat swapping and 1 trial = 1 cloud worker
loop run examples/figgie.py -s 2@anthropic/claude-opus-4-6 -s 2@openai/gpt-5.2 --swap seat_0,seat_2 --cloud modal --n-concurrent 10

# Sabotage (many vs many): mixed frontier table on hidden-team social deduction
loop run examples/sabotage.py -s 3@anthropic/claude-opus-4-6 -s 2@openai/gpt-5.2 --seed 42

# Outpost (many vs world): 4-agent crew coordinating private sensors to survive 6 crisis cycles
loop run examples/outpost.py -s 4@anthropic/claude-opus-4-6 --seed 42

# The bazaar marketplace: pause mid-round and branch from saved state
loop run examples/bazaar.py -s 2@policy:random --seed 1 --stop-at tick=1
loop run examples/bazaar.py -s 2@policy:random --from runs/<job_id>/trial-000 -n 4
```

Cloud workers receive only allowlisted model-provider API keys/endpoints (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `AZURE_API_KEY`/`BASE`/`VERSION`, `HF_TOKEN`, ...) and non-control-plane `LOOP_*` settings; forward anything else explicitly with `LOOP_WORKER_ENV=MY_CUSTOM_API_KEY,OTHER_VAR`.

## Commands

- `loop run <path|suite.toml>` — execute contracts into `./runs/<job_id>/<trial_id>/` (supports `--set k=v`, `claude-code:<model>`, `?thinking=...&effort=...`)
- `loop inspect <target>` — inspect a job or trial through `public`, `seat:<id>`, or `kernel` lens (`--summary` with cross-trial stats, `--raw`, `--json`)
- `loop view <target>` — render an offline interactive HTML Replay Studio (`--open` launches in browser; shows thinking/calls on `seat:<id>`)
- `loop export atif <target>` — export validated Harbor `ATIF-v1.8` trajectories
- `loop kit` — list authoring helpers with schemas and copyable snippets (`--json` for agents)
- `loop init [dir] [-t figgie|sabotage|outpost]` — scaffold a runnable starter contract (`contract.toml` + `contract.py`)
- `loop doctor [harbor|claude]` — verify local Harbor / Docker or Claude Code subscription prerequisites

## Status

`v0.2.6` implements the complete 11-module `loop` core runtime (`SPEC-LOOP-CORE` v8.0) with offline HTML Replay Studio (`viewer.html`), readable human/AI terminal output + cross-trial summaries, built-in `claude-code:<model>` subscription seats, `--set k=v` overrides, `TickKit.phase_actions()`, per-seat `stdout.log`, and `?thinking=&effort=` LLM options.

## License

Apache-2.0
