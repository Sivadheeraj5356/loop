# AGENTS.md — `loop` (`outerloop-stack/loop`, Apache-2.0)

> Incorporates principles from the Clanker Constitution v2026.11.30 (© 2026 Kenn Software LLC, CC BY 4.0, https://github.com/kenn-io/constitution), adapted for this greenfield build.

## Architecture & File Ceilings (11 Flat Files, ≤4,650 Total LOC)
No sub-packages or unlisted files in `src/loop/`. Every file has a hard CI LOC cap:
- `src/loop/core.py` (≤700): **STDLIB ONLY.** 8 dataclasses, 2 Protocols (`Environment`, `ActionPort`), runtime, named RNG, `redact()`, schema-driven `policy:random`.
- `src/loop/store.py` (≤250): `events.jsonl` writer/reader, atomic `result.json`, `state.json`, run discovery/inspection, infra retries. Imports `core.py` (never vice versa).
- `src/loop/kit.py` (≤500): `TickKit` (Pydantic) + 4 plain helpers (`PublicBoard`, `PrivateDMs`, `AtomicLedger`, `Marketplace` vendoring MIT schemas by copy).
- `src/loop/llm.py` (≤600): Native Anthropic, native OpenAI Responses, LiteLLM (`drop_params=False`) → `calls.jsonl`.
- `src/loop/mcp.py` (≤400): Capability-URL Streamable-HTTP MCP bridge over `ActionPort`.
- `src/loop/harbor.py` (≤350): Harbor CLI subprocess (`--env` passthrough, `SIGINT` ladder, L0+L1 doctor) + local `argv` seat.
- `src/loop/rl.py` (≤350): **NEVER imports `llm` or `litellm`.** vLLM TITO / Tinker → `turns.jsonl` + `harvest()`.
- `src/loop/adapter.py` (≤300): Python venv-subprocess 3-message JSONL shim (`event`, `complete`, `outcome`), fd-1 dup, API-key scrub.
- `src/loop/export.py` (≤450): Vendored `ATIF-v1.8` exporter + zero-dep HTML `loop view` (stdout/`-o`), strictly over `redact()`.
- `src/loop/cloud.py` (≤250): 100% cloud orchestration (1 trial = 1 remote worker on Daytona / AWS / Modal → sealed trial dir).
- `src/loop/cli.py` (≤500): Lazy Typer CLI (7 commands, ≤12 `run` flags), live stream, `loop kit`, `@human`, `--swap`, `suite.toml`.

## Non-Negotiable Operating Rules
1. **Honor the slice card:** Work strictly inside the assigned slice card (`slices/S*.md`) and owned files. Only the kernel author edits `core.py`, `store.py`, or `cli.py`.
2. **Red → Green TDD on `main`:** Failing behavioral & Hypothesis property tests land first (as `xfail(strict=True)` so `main` stays green); remove `xfail` as tests pass.
3. **Verify real behavior:** Test contracts, invariants, and real serialized bytes—never mocks mirroring implementation logic or wall-clock speedups.
4. **Commit often (atomic local checkpoints):** Separate structural from behavioral commits (`tidy:` pure refactor/de-slop, `feat:`/`fix:` behavior + tests, `test:` red tests, `rip:` delete & rewrite). Commit locally after every small cohesive unit/file/fix passes targeted tests (and run `make check` before the final commit) so any change rolls back cleanly. Never run `git push` from a coding agent; the orchestrator pushes verified green checkpoints to `origin/main`.
5. **Anti-mudball guardrails (CI-enforced):**
   - `core.py` imports Python stdlib only; `rl.py` never imports `loop.llm` or `litellm`.
   - Cyclomatic complexity `C901 ≤ 12`; **zero `# noqa: C901`** suppressions.
   - No `Protocol`/ABC with `<2` in-tree implementations; no `*Manager`, `*Handler`, or `*Registry` classes.
   - No new on-disk file format without removing/merging an existing one.
   - No ≥8-line duplicated code blocks or unused symbols (`vulture`).
6. **Rip-it-down trigger:** If a file hits >85% of its LOC cap before the demo runs, needs `# noqa: C901`, fails the same review finding twice, or can't be explained in one sentence, run `git checkout sN-start -- src/loop/<file>.py`, keep tests, commit `rip:`, and rewrite clean.

## Verification Command (Must Pass Before Every Commit)
```bash
make check
```
Runs `ruff check`, `lint-imports`, `vulture`, and `pytest` (including `tests/test_architecture.py`).

## Gotchas (≤15 lines — compound lessons here)
- Harbor `cli/trials.py` installs zero `SIGTERM` handlers: always tear down Harbor via `SIGINT` → wait → `SIGKILL` pgid → `docker compose down`.
- Gemini CLI hard-fails on MCP HTTP headers: capability URL (`/mcp/<token>`) is the sole auth mechanism.
- `SeatSpec.role` is strictly public structure (`buyer`/`seller`/`player`); secret factions (werewolf/villager) go via `ctx.rng()` + `vis=(seat_id,)`.
- **Terminology:** Executable multi-agent games/mechanisms are always **contracts** (never "sims" or "simulations"); runs produce sealed **trials** across **seats** inspected through a **lens**.
