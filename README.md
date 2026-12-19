# loop

Open-source CLI and execution runtime for running multi-agent economic **contracts** across frontier models, open-weight models, CLI agent harnesses (via Harbor), and RL trainers.

Maintained by [Outerloop AI](https://github.com/outerloop-ai) under [outerloop-stack](https://github.com/outerloop-stack/loop).

## Vocabulary

Use these four terms consistently when authoring, running, or discussing `loop` (including in coding-agent prompts):

- **Contract** — an executable multi-agent game or mechanism (`contract.py` + `contract.toml`) specifying seats, rules, visibility, and deterministic verifiable outcomes.
- **Seat** — one player slot (`seat_0`, `seat_1`, ...) bound to an LLM, CLI harness, human, or baseline policy via `-s`.
- **Trial** — one seeded, sealed execution of a contract under `./runs/<job_id>/<trial_id>/`.
- **Lens** — a strict visibility projection enforced on every read: `inspect` supports `public`, `seat:<id>`, or `kernel`; `export atif` strictly accepts `public` or `seat:<id>`; the HTML `view` also accepts `all` (every seat's private hands and thought streams, never a `kernel` event), never `kernel`.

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

`loop init` ships **four starter contracts** directly inside the PyPI package (no clone needed), covering the three multi-agent archetypes plus a live trading floor (`loop init mafia` scaffolds Mafia in `./mafia`; `loop init ./my-game -t pit` picks any template):

| Template (`-t`) | Archetype | Contract | `loop.kit` primitives shown |
|---|---|---|---|
| `figgie` *(default)* | **1 vs Many** *(free-for-all)* | **[Figgie](https://www.figgie.com/)** — Jane Street open-outcry card trading (4 or 5 seats, `$350` bank, `$200` pot, `$1–$99` quotes, 2 rounds of 25 ticks) | `TurnContract`, `AtomicLedger`, private hands (`vis=(seat,)`), multi-round carryover |
| `mafia` | **Many vs Many** *(team vs team)* | **Mafia** — classic social deduction (7 seats by default, 6–9: 2 Mafia, 1 Doctor, 1 Detective, 3 Villagers; open debate until someone calls a vote, then strict-majority votes with revotes) | `phase_actions()`, secret roles (`vis=(seat,)`), Mafia `PrivateDMs`, `PublicBoard` debate |
| `pandemic` | **Many vs World** *(team vs contract)* | **Pandemic** — 4 specialists (`medic`, `scientist`, `researcher`, `dispatcher`) vs 3 diseases across 12 cities (16 cubes per strain, 12 rounds) | Asymmetric private hands (`vis=(seat,)`), `PublicBoard`, chain-reaction outbreaks & epidemics |
| `pit` | **Live floor** *(continuous, real time)* | **Pit** — the Chicago Board of Trade card game (3–5 seats talk and shout trades at once; equal-count shouts fill instantly, partial counter-offers can be accepted; first to corner a commodity rings the bell; 90 s or 120 actions) | `LiveContract` (`on_action`, `duration_s`, `max_actions`), `--stop-at action=N` |

### Three ways to write a contract

| Style | Use it for | Core hook |
|---|---|---|
| `TurnContract` (`loop.kit`) | rounds: `Simultaneous` (everyone moves, then resolve) or `Sequential` turns | `step(state, actions, rng, emit)` |
| `LiveContract` (`loop.kit`) | continuous / real-time floors: auctions, negotiation pits, races | `on_action(state, seat_id, action, rng, emit)` |
| raw `Environment` (`loop.core`) / `loop.adapter` | full control, or wrapping an existing Python repo | `act` / `wait`, or a JSONL subprocess |

All three pause (`--stop-at`), resume (`--from`), replay (`loop view`) and export (`loop export atif`) the same way. `loop kit` prints the helpers with copyable snippets; **`loop kit --llms`** prints [`llms.txt`](llms.txt), a compact reference written for coding agents (paste it into your agent's context). Python users can load any contract with `from loop import load_contract`.

```bash
# Discover the authoring kit (TurnContract, LiveContract, PublicBoard, PrivateDMs, AtomicLedger, Marketplace)
loop kit
loop kit --llms > llms.txt   # the full agent-facing reference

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
loop view latest --lens all --open    # every hand and every agent's thought stream

# Many vs Many — classic Mafia (compare public lens vs a Mafia or Detective seat lens!)
loop init ./mafia -t mafia
loop run ./mafia -s 7@policy:random --seed 7
loop inspect latest --lens public

# Many vs World — 4 Pandemic specialists racing to cure 3 diseases before outbreaks overwhelm the map
loop init ./pandemic -t pandemic
loop run ./pandemic -s 4@policy:random --seed 7
loop inspect latest --lens public

# Live floor — Pit: every seat shouts at once, trades fill instantly (no turns)
loop init pit
loop run ./pit -s 4@policy:random --seed 7 --set max_actions=200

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
loop run examples/figgie.py -s 2@anthropic/claude-opus-5-5 -s 2@openai/gpt-5.2 --swap seat_0,seat_2 --cloud modal --n-concurrent 10

# Mafia (many vs many): mixed frontier table on hidden-team social deduction
loop run examples/mafia.py -s 4@anthropic/claude-opus-5-5 -s 3@openai/gpt-5.2 --seed 42

# Pandemic (many vs world): 4 specialists coordinating private hands to cure 3 diseases
loop run examples/pandemic.py -s 4@anthropic/claude-opus-5-5 --seed 42

# The bazaar marketplace: pause mid-round and branch from saved state
loop run examples/bazaar.py -s 2@policy:random --seed 1 --stop-at tick=1
loop run examples/bazaar.py -s 2@policy:random --from runs/<job_id>/trial-000 -n 4
```

Cloud workers receive only allowlisted model-provider API keys/endpoints (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `AZURE_API_KEY`/`BASE`/`VERSION`, `HF_TOKEN`, ...) and non-control-plane `LOOP_*` settings; forward anything else explicitly with `LOOP_WORKER_ENV=MY_CUSTOM_API_KEY,OTHER_VAR`.

## Commands

- `loop run <path|suite.toml>` — execute contracts into `./runs/<job_id>/<trial_id>/` (supports `--set k=v`, `claude-code:<model>`, `?thinking=...&effort=...`)
- `loop inspect <target>` — inspect a job or trial through `public`, `seat:<id>`, or `kernel` lens (`--summary` with cross-trial stats, `--raw` full uncollapsed text, `--json` machine-readable JSON)
- `loop view <target>` — render an offline interactive HTML Replay Studio (`--lens public | all | seat:<id>`; `--open` launches in browser; `all` shows every hand and every seat's thinking, `seat:<id>` that seat's own)
- `loop export atif <target>` — export validated Harbor `ATIF-v1.8` trajectories
- `loop kit` — the 3 contract styles and 4 helpers with copyable snippets (`--json` for tools, `--llms` for the full agent reference)
- `loop init [dir] [-t figgie|mafia|pandemic|pit]` — scaffold a runnable starter contract (`contract.toml` + `contract.py`)
- `loop doctor [harbor|claude]` — verify local Harbor / Docker or Claude Code subscription prerequisites

## Status

`v0.2.12` closes bugs caught by multi-config live playtest thought logs across all four starters and the runtime: `TurnContract` now seals partial-awaiting `tick` events as `vis="kernel"` so hidden-role night phases (like Mafia) never expose active power-role seats; `llm.py` drains concurrent live-floor events and refreshes newly unlocked tools after rejections on `LiveContract`s; `human` seats refresh per-phase tool schemas each turn; all four starters generate dynamic `rules` matching their resolved `[params]` and narrow tool schemas trial-statically (never advertising nonexistent seats or undealt commodities, and keeping `llm.py`'s frozen tool catalog valid across trades); Pandemic emits the `cities` city-to-strain map, declares all five `[params]` in `loop init -t pandemic`, and returns exact legality diagnostics; Figgie emits `cards_each`, `ticks_left`, and public `talk` on passes with `say`; Pit clears stale incoming counters on cancel and re-shout.

`v0.2.11` is playtest-driven: Mafia defaults to 7 seats (2 Mafia, 1 Doctor, 1 Detective, 3 Villagers) and 8 days: players debate (`speak`) until someone sets `call_vote=True` (at most `max_debate_rounds = 4`), then vote with an optional `reason`; a strict majority of the living (4 of 7) eliminates, otherwise the tally is shown and the town revotes (up to `max_vote_rounds = 3`); Pit traders talk on the floor (`say`) and make partial counter-offers (`counter`, `accept`) under strict 9-card conservation; Figgie orders carry table talk; Pandemic re-sends a hand the moment it changes; the starters run longer by default (Figgie 2 rounds × 25 ticks, Pit 90 s / 120 actions, Pandemic 16 cubes per strain; `--set` still overrides); random seats yield on their first 20 rejections. `loop view --lens all` adds a spectator lens: every private hand plus every seat's token-scrubbed thought stream (never a `kernel` event), and the Replay Studio is now a calm, light-first editorial page: a two-sentence rules blurb, a perspective switcher (All hands · Public · each seat), live hands, speech and thought bubbles on every player at each ▶ Play step, and a plain-English Story feed, with Charts & Metrics, Raw Log and Agent one tab away.

`v0.2.10` is "show, don't tell": `loop view` opens on a result hero (outcome banner, ranked standings bars that fold to the top 5 + bottom 3 past 10 seats, KPI gauges) and live stage boards synced to the scrubber with ▶ Play at 1×/2×/4×: a Figgie order-book ladder, a Mafia town circle with phases, reveals and vote tallies, a Pandemic disease-network map, and a Pit open-outcry floor, all lens-respecting, while any other contract keeps the generic timeline and charts. `loop inspect --summary` gains an outcome headline, bounded-metric gauges and (on a TTY) proportional standings bars; the live `loop run` stream reads like play-by-play (`seat_0 bought ♠ @ 14 from seat_2`). `--lens kernel` now shows the sealed fault reason on `trial.end` too, and `LiveContract`'s internal `_settle` became `_kit_settle` so a contract's own `_settle` helper no longer breaks it.

`v0.2.9` makes `latest` pick the newest job by modification time (custom dirs like `runs/rl-0` no longer shadow new runs), prints the interpreter path in `loop --version`, and grows `llms.txt` with runnable recipes for wrapping external repos (`loop.adapter`) and $0 offline RL (`make_rl_seat` + `httpx.MockTransport` + `harvest()`), plus per-seat auth env vars.

`v0.2.8` adds `LiveContract` (continuous real-time contracts, with the classic **Pit** starter), renames `TickKit` to `TurnContract` (the old names stay as aliases), a public `loop.load_contract()`, a bundled `llms.txt` (`loop kit --llms`) and smarter `loop init`. `v0.2.7` implements the complete 11-module `loop` core runtime (`SPEC-LOOP-CORE` v8.0) with a redesigned offline HTML Replay Studio (`viewer.html`: executive strip, `Timeline | Metrics | Agent` tabs, burst folding, shape-aware book/matrix cards, paired agent turns), Rich TTY terminal output + `stdout.log` agent digests + action tallies, built-in `claude-code:<model>` subscription seats, `--set k=v` overrides, `phase_actions()`, and three classic starter contracts (`figgie`, `mafia`, `pandemic`).

## License

Apache-2.0
