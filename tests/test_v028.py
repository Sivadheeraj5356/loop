"""v0.2.8: `LiveContract` (+ the Pit starter), `TurnContract` naming with v0.2.7 aliases, the
public `load_contract`, `llms.txt` / `loop kit --llms`, smarter `loop init`, and plain wording."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import pytest

from loop import kit
from loop.core import Event, Outcome, SeatSpec, Trial, random_seat, redact, run_trial

ROOT = Path(__file__).resolve().parents[1]
LOOP = Path(sys.executable).parent / "loop"
PIT_PATH = ROOT / "examples" / "pit.py"
SIM_WORD = re.compile(r"\bsim(s|ulation|ulations|ulate|ulated|ulator)?\b", re.IGNORECASE)


def _loop(cwd: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=120, env={**os.environ, **env})


def _pit() -> type:
    from loop import load_contract
    return load_contract(PIT_PATH)


# ------------------------------------------------------------------ a tiny LiveContract


class Tap(kit.Action):
    """Tap the floor once."""
    note: int = 0


class Floor(kit.LiveContract):
    actions = (Tap,)

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return (SeatSpec("a", "p", "env_managed"), SeatSpec("b", "p", "env_managed"))

    def on_action(self, state: Any, seat_id: str, action: Any, rng: Any, emit: Any) -> None:
        emit("tapped", {"seat": seat_id, "n": state.tick})


def _trial(params: dict[str, Any] | None = None, seed: int = 1,
           seats: tuple[str, ...] = ("a", "b")) -> Trial:
    return Trial("t", "floor", params or {}, seed, "main", tuple((s, "x") for s in seats))


async def _owed(seat_id: str, port: Any, cursor: int = 0) -> Any:
    """Observe until the seat is owed a move (the ready barrier lifts once all connect)."""
    while not (obs := await port.observe(seat_id, cursor, 1.0)).action_token:
        assert obs.status != "ended"
        cursor = obs.cursor
    return obs


async def _idle(seat_id: str, port: Any, _rng: Any) -> None:
    cursor = 0
    while (obs := await port.observe(seat_id, cursor, 0.05)).status != "ended":
        cursor = obs.cursor


async def test_live_seat_acts_repeatedly_while_another_holds_one_open_token() -> None:
    b_token: list[str] = []
    a_done = asyncio.Event()

    async def seat_a(seat_id: str, port: Any, _rng: Any) -> None:
        acks = []
        for _ in range(3):  # three moves in a row: no round barrier waits for `b`
            obs = await _owed(seat_id, port)
            acks.append(await port.act(seat_id, obs.action_token, "tap", {"note": 1}))
        assert [a.status for a in acks] == ["accepted"] * 3
        a_done.set()
        await _idle(seat_id, port, None)

    async def seat_b(seat_id: str, port: Any, _rng: Any) -> None:
        obs = await _owed(seat_id, port)
        b_token.append(obs.action_token)  # owed a move from the start...
        await a_done.wait()
        ack = await port.act(seat_id, obs.action_token, "tap", {})  # ...and it never went stale
        assert ack.status == "accepted", ack
        await _idle(seat_id, port, None)

    class Four(Floor):
        max_actions = 4

    log: list[Event] = []
    out = await run_trial(Four(), _trial(), {"a": seat_a, "b": seat_b}, log.append)
    assert (out.status, out.metrics) == ("completed", {"actions": 4}), out
    taps = [e.data["seat"] for e in log if e.kind == "tapped"]
    assert taps == ["a", "a", "a", "b"] and b_token[0]
    assert not any(e.kind == "tick" for e in log)  # no rounds at all


async def test_live_duration_s_ends_the_floor_by_wall_clock_via_on_timeout() -> None:
    class Timed(Floor):
        duration_s = 0.3

        def on_timeout(self, state: Any, rng: Any, emit: Any) -> Outcome:
            emit("bell", {"actions": state.tick})
            return Outcome("completed", None, {"actions": state.tick, "rang": 1})

    log: list[Event] = []
    began = time.monotonic()
    out = await run_trial(Timed(), _trial(), {"a": _idle, "b": _idle}, log.append)
    took = time.monotonic() - began
    assert (out.status, out.metrics) == ("completed", {"actions": 0, "rang": 1}), out
    assert 0.25 <= took < 5, took
    assert [e.kind for e in log][-2:] == ["bell", "trial.end"]


async def test_live_max_actions_caps_a_random_floor_deterministically() -> None:
    class Capped(Floor):
        max_actions = 7

    logs = []
    for _ in range(2):
        log: list[Event] = []
        out = await run_trial(Capped(), _trial(seed=5), dict.fromkeys("ab", random_seat),
                              log.append)
        assert (out.status, out.metrics) == ("completed", {"actions": 7}), out
        logs.append([(e.kind, e.data) for e in log if e.kind == "tapped"])
    assert len(logs[0]) == 7 and logs[0] == logs[1]


async def test_live_unknown_schema_and_illegal_actions_are_rejected_without_counting() -> None:
    class Picky(Floor):
        max_actions = 1

        def legal(self, state: Any, seat_id: str, action: Any) -> str | None:
            return "odd notes only" if action.note % 2 == 0 else None

    acks: list[Any] = []

    async def seat_a(seat_id: str, port: Any, _rng: Any) -> None:
        obs = await _owed(seat_id, port)
        for name, payload in (("nope", {}), ("tap", {"note": "x"}), ("tap", {"note": 2}),
                              ("tap", {"note": 3})):
            acks.append(await port.act(seat_id, obs.action_token, name, payload))
        await _idle(seat_id, port, None)

    out = await run_trial(Picky(), _trial(), {"a": seat_a, "b": _idle})
    assert out.metrics == {"actions": 1}
    assert [(a.status, a.code) for a in acks] == [
        ("rejected", "unknown_action"), ("rejected", "schema_invalid"),
        ("rejected", "illegal_action"), ("accepted", None)]


async def test_live_stop_at_action_pauses_and_from_resumes_to_the_same_cap() -> None:
    Pit = _pit()
    seats = tuple(f"seat_{i}" for i in range(4))
    params = {"max_actions": 30}
    saved: list[dict[str, Any]] = []
    paused = await run_trial(Pit(), _trial(params, 3, seats), dict.fromkeys(seats, random_seat),
                             stop_at=("action", 12), on_pause=saved.append)
    assert (paused.status, paused.metrics) == ("paused", {"action": 12}), paused
    assert saved[0]["state"]["tick"] == 12
    hands = saved[0]["state"]["hands"]
    assert all(sum(h.values()) == 9 for h in hands.values())
    log: list[Event] = []
    done = await run_trial(Pit(), _trial(params, 3, seats), dict.fromkeys(seats, random_seat),
                           log.append, initial_state=saved[0])
    assert done.status == "completed" and done.metrics["actions"] == 30, done
    reopened = [e for e in log if e.kind == "hand"]  # opening re-emits, never re-deals
    assert {e.vis[0]: e.data["hand"] for e in reopened} == hands
    at_zero = await run_trial(Pit(), _trial(params, 3, seats), dict.fromkeys(seats, random_seat),
                              stop_at=("action", 0), on_pause=saved.append)
    assert (at_zero.status, at_zero.metrics) == ("paused", {"action": 0})


# ------------------------------------------------------------------ Pit rules


class _Emit:
    def __init__(self) -> None:
        self.log: list[tuple[str, dict[str, Any], Any]] = []

    def __call__(self, kind: str, data: dict[str, Any], *, vis: Any = "public",
                 seat: str | None = None) -> None:
        self.log.append((kind, json.loads(json.dumps(data)), vis))


def _table(hands: dict[str, dict[str, int]]) -> tuple[Any, Any]:
    Pit = _pit()
    env = Pit()
    env.seat_ids = tuple(hands)
    return env, env.State(hands=hands)


def _act(env: Any, state: Any, seat: str, name: str, emit: _Emit, **payload: Any) -> Any:
    action = env._tools[name][1].model_validate(payload)
    if reason := env.legal(state, seat, action):
        return reason
    out = env.on_action(state, seat, action, None, emit)
    state.tick += 1
    return out


def test_pit_shouts_match_instantly_on_equal_counts_and_keep_suits_private() -> None:
    hands = {"seat_0": {"wheat": 5, "corn": 4, "oats": 0},
             "seat_1": {"wheat": 2, "corn": 3, "oats": 4},
             "seat_2": {"wheat": 2, "corn": 2, "oats": 5}}
    env, state, emit = *_table(hands), _Emit()
    assert _act(env, state, "seat_0", "bid", emit, count=2, commodity="wheat") is None
    assert state.shouts == {"seat_0": [2, "wheat"]} and state.trades == 0
    assert _act(env, state, "seat_2", "bid", emit, count=3, commodity="oats") is None
    assert _act(env, state, "seat_1", "bid", emit, count=2, commodity="oats") is None  # fills
    assert state.trades == 1 and state.shouts == {"seat_2": [3, "oats"]}
    assert state.hands["seat_0"] == {"wheat": 3, "corn": 4, "oats": 2}
    assert state.hands["seat_1"] == {"wheat": 4, "corn": 3, "oats": 2}
    for suit in ("wheat", "corn", "oats"):  # cards are conserved
        assert sum(h[suit] for h in state.hands.values()) == sum(h[suit] for h in hands.values())
    public = [(k, d) for k, d, vis in emit.log if vis == "public"]
    assert public == [("shout", {"seat": "seat_0", "count": 2}),
                      ("shout", {"seat": "seat_2", "count": 3}),
                      ("shout", {"seat": "seat_1", "count": 2}),
                      ("trade", {"seats": ["seat_1", "seat_0"], "count": 2})]
    private = [(vis, d["gave"], d["got"]) for k, d, vis in emit.log if k == "hand.update"]
    assert private == [(("seat_1",), "oats", "wheat"), (("seat_0",), "wheat", "oats")]


def test_pit_legality_cancel_and_cornering_win() -> None:
    hands = {"seat_0": {"wheat": 9, "corn": 0, "oats": 0},
             "seat_1": {"wheat": 0, "corn": 5, "oats": 4},
             "seat_2": {"wheat": 0, "corn": 4, "oats": 5}}
    env, state, emit = *_table(hands), _Emit()
    assert "hold 0 corn" in _act(env, state, "seat_0", "bid", emit, count=1, commodity="corn")
    assert "no open shout" in _act(env, state, "seat_1", "cancel", emit)
    assert "corner needs all 9" in _act(env, state, "seat_1", "corner", emit)
    _act(env, state, "seat_1", "bid", emit, count=4, commodity="oats")
    assert _act(env, state, "seat_1", "cancel", emit) is None and state.shouts == {}
    out = _act(env, state, "seat_0", "corner", emit)
    assert out.status == "completed" and out.reason == "seat_0 cornered wheat"
    assert out.metrics == {"winner": 0, "cornered": 1, "trades": 0, "shouts": 1, "actions": 3,
                           "best_suit_seat_0": 9, "best_suit_seat_1": 5, "best_suit_seat_2": 5}
    assert all(isinstance(v, int) for v in out.metrics.values())  # flat numeric metrics
    assert emit.log[-1] == ("bell", {"seat": "seat_0", "commodity": "wheat"}, "public")


async def test_pit_random_floor_deals_privately_and_never_leaks_hands_publicly() -> None:
    Pit = _pit()
    seats = tuple(f"seat_{i}" for i in range(5))
    log: list[Event] = []
    out = await run_trial(Pit(), _trial({"seats": 5}, 11, seats),
                          dict.fromkeys(seats, random_seat), log.append)
    assert out.status == "completed" and out.metrics["actions"] == 60, out
    assert out.metrics["winner"] == -1 and out.metrics["cornered"] == 0
    dealt = {e.vis[0]: e.data["hand"] for e in log if e.kind == "hand"}
    assert set(dealt) == set(seats) and all(sum(h.values()) == 9 for h in dealt.values())
    assert set(next(iter(dealt.values()))) == {"wheat", "corn", "oats", "barley", "rye"}
    last = dict(dealt)
    for e in log:
        if e.kind == "hand.update":
            assert e.vis == (e.data and next(s for s in seats if e.vis == (s,)),)
            last[e.vis[0]] = e.data["hand"]
    for suit in dealt["seat_0"]:
        assert sum(h[suit] for h in last.values()) == 9
    assert out.metrics["trades"] == sum(e.kind == "trade" for e in log)
    public = redact(log, "public")
    assert not any(e.kind in ("hand", "hand.update", "action") for e in public)
    for e in public:
        if e.kind in ("shout", "trade"):
            assert "commodity" not in e.data and not set(e.data) & {"wheat", "corn", "oats"}


async def test_pit_trade_fills_in_real_time_between_two_scripted_seats() -> None:
    Pit = _pit()
    seats = ("seat_0", "seat_1", "seat_2")
    shouted = asyncio.Event()

    def trader(first: bool) -> Any:
        async def play(seat_id: str, port: Any, _rng: Any) -> None:
            await _owed(seat_id, port)
            dealt = (await port.observe(seat_id, 0)).events  # cursor 0: the whole own view
            hand = next(e.data["hand"] for e in dealt if e.kind == "hand")
            if not first:
                await shouted.wait()
            suit = next(c for c, k in hand.items() if k >= 2)
            obs = await _owed(seat_id, port)
            ack = await port.act(seat_id, obs.action_token, "bid", {"count": 2, "commodity": suit})
            assert ack.status == "accepted", ack
            shouted.set()
            await _idle(seat_id, port, None)
        return play

    log: list[Event] = []
    out = await run_trial(Pit(), _trial({"seats": 3, "max_actions": 2}, 2, seats),
                          {"seat_0": trader(True), "seat_1": trader(False), "seat_2": _idle},
                          log.append)
    assert out.metrics["trades"] == 1 and out.metrics["actions"] == 2, out
    kinds = [e.kind for e in log if e.vis == "public" and e.kind not in ("trial.start",)]
    assert kinds == ["floor.open", "shout", "shout", "trade", "floor.close", "trial.end"]


# ------------------------------------------------------------------ names & public API


def test_turn_contract_names_and_v027_aliases_are_the_same_classes() -> None:
    from loop.kit import ContractState, TickKit, TickState, TurnContract
    assert TickKit is TurnContract and TickState is ContractState
    assert issubclass(kit.LiveContract, kit._ContractKit)
    assert issubclass(TurnContract, kit._ContractKit)
    for name in ("figgie", "mafia", "pandemic", "bazaar"):
        source = (ROOT / "examples" / f"{name}.py").read_text()
        assert "TurnContract" in source and "TickKit" not in source, name


async def test_legacy_tickkit_contract_still_runs_unchanged() -> None:
    from loop import load_contract
    phased = load_contract(ROOT / "tests" / "fixtures" / "phased")
    assert "TickKit" in (ROOT / "tests" / "fixtures" / "phased" / "contract.py").read_text()
    assert issubclass(phased, kit.TurnContract)
    seats = tuple(s.seat_id for s in phased().seats({}))
    out = await run_trial(phased(), _trial({"ticks": 4}, 1, seats),
                          dict.fromkeys(seats, random_seat))
    assert out.status == "completed", out


def test_load_contract_is_public_and_refuses_ambiguous_files(tmp_path: Path) -> None:
    import loop
    from loop.core import load_contract
    assert loop.load_contract is load_contract and "load_contract" in loop.__all__
    assert load_contract(str(PIT_PATH)).__name__ == "Pit"
    with pytest.raises(ValueError, match="expected a .py file"):
        load_contract(tmp_path / "missing.py")
    (tmp_path / "none.py").write_text("X = 1\n")
    with pytest.raises(ValueError, match="exactly one Environment class, found 0"):
        load_contract(tmp_path / "none.py")
    two = PIT_PATH.read_text() + "\n\nclass Pit2(Pit):\n    pass\n"
    (tmp_path / "two.py").write_text(two)
    with pytest.raises(ValueError, match="found 2"):
        load_contract(tmp_path / "two.py")
    proc = _loop(tmp_path, "run", "none.py", "-s", "policy:random")
    assert proc.returncode == 2 and "exactly one Environment class" in proc.stderr


# ------------------------------------------------------------------ loop init


def test_init_picks_the_template_from_a_bare_directory_name(tmp_path: Path) -> None:
    cases = [(("init", "mafia"), "mafia", "Mafia"), (("init", "pit"), "pit", "Pit"),
             (("init", "pandemic"), "pandemic", "Pandemic"),
             (("init", "./my-game"), "my-game", "Figgie"),
             (("init", "./custom", "-t", "pit"), "custom", "Pit"),
             (("init", "./other", "-t", "mafia"), "other", "Mafia"),
             (("init", "mafia2", "--template", "figgie"), "mafia2", "Figgie")]
    for args, folder, title in cases:
        proc = _loop(tmp_path, *args)
        assert proc.returncode == 0, proc.stderr
        body = (tmp_path / folder / "contract.py").read_text()
        assert body.lstrip('"').startswith(title), (args, body[:40])
        toml = (tmp_path / folder / "contract.toml").read_text()
        assert tomllib.loads(toml)["contract"]["id"] == folder.replace("-", "_")
        assert "sims" not in toml and "terminology" not in toml.lower()
    assert _loop(tmp_path, "init", "x", "-t", "nope").returncode == 2


def test_pit_scaffold_runs_fast_and_takes_set_overrides(tmp_path: Path) -> None:
    assert _loop(tmp_path, "init", "pit").returncode == 0
    params = tomllib.loads((tmp_path / "pit" / "contract.toml").read_text())["params"]
    assert params == {"seats": 4, "duration_s": 30.0, "max_actions": 60}
    began = time.monotonic()
    proc = _loop(tmp_path, "run", "pit", "-s", "4@policy:random", "--set", "max_actions=9",
                 "--set", "duration_s=5", "--quiet")
    assert proc.returncode == 0, proc.stderr
    assert time.monotonic() - began < 20
    seen = json.loads(_loop(tmp_path, "inspect", "latest", "--json").stdout)
    assert seen["trials"][0]["result"]["metrics"]["actions"] == 9


# ------------------------------------------------------------------ llms.txt & loop kit


def test_loop_kit_llms_prints_the_bundled_reference_with_plain_wording(tmp_path: Path) -> None:
    text = _loop(tmp_path, "kit", "--llms").stdout
    assert text == (ROOT / "llms.txt").read_text(encoding="utf-8")
    for needle in ("TurnContract", "LiveContract", "Environment", "load_contract",
                   "make_rl_seat", "harvest(", "--enable-prefix-caching", "policy:random",
                   "py=<mod>:<fn>", "claude-code:<model>", "litellm/openrouter/",
                   "litellm/hosted_vllm/", "exec:<cmd>", "harbor:<agent>", "AtomicLedger",
                   "PublicBoard", "PrivateDMs", "Marketplace", '"kernel"', "--stop-at",
                   "--from", "--cloud modal", "export atif", "loop doctor", "--swap"):
        assert needle in text, needle
    assert not SIM_WORD.search(text), SIM_WORD.search(text)
    assert 100 <= len(text.splitlines()) <= 180


async def test_llms_txt_contract_snippets_run_as_written(tmp_path: Path) -> None:
    from loop import load_contract
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "llms.txt").read_text(), re.S)
    styles = [b for b in blocks if "class " in b and "load_contract" not in b]
    assert len(styles) == 2
    for i, block in enumerate(styles):
        (tmp_path / f"c{i}.py").write_text(block)
        env_cls = load_contract(tmp_path / f"c{i}.py")
        seats = tuple(s.seat_id for s in env_cls().seats({}))
        out = await run_trial(env_cls(), _trial({}, 4, seats), dict.fromkeys(seats, random_seat))
        assert out.status == "completed" and "winner" in out.metrics, out


def test_loop_kit_leads_with_the_three_styles_and_ends_with_the_llms_hint(tmp_path: Path) -> None:
    text = _loop(tmp_path, "kit").stdout
    head = text.split("\n\n", 1)[0]
    for style in ("TurnContract", "LiveContract", "Environment"):
        assert style in head, head
    assert text.rstrip().endswith("Full LLM/agent reference: loop kit --llms")
    order = [text.index(f"{n}: ") for n in ("TurnContract", "LiveContract", "PublicBoard",
                                            "PrivateDMs", "AtomicLedger", "Marketplace")]
    assert order == sorted(order) and text.index("py=<mod>:<fn>") > order[-1]


def test_wheel_bundles_llms_txt_and_the_pit_template() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    bundled = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert bundled["llms.txt"] == "loop/llms.txt"
    assert bundled["examples/pit.py"] == "loop/pit.template"


# ------------------------------------------------------------------ wording & help


def test_no_negative_terminology_preambles_in_user_facing_text() -> None:
    files = [*(ROOT / "src").rglob("*.py"), *(ROOT / "src").rglob("*.html"),
             *(ROOT / "examples").glob("*.*"), ROOT / "README.md", ROOT / "llms.txt"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for phrase in ("not simulations", 'never "sim', "Terminology:", "never call them"):
            assert phrase.lower() not in text.lower(), (path, phrase)
        assert not SIM_WORD.search(text), (path, SIM_WORD.search(text))


def test_help_text_is_positive_and_never_truncated_at_80_columns(tmp_path: Path) -> None:
    top = _loop(tmp_path, "--help", COLUMNS="200").stdout
    assert "executable games and mechanisms with deterministic rules" in " ".join(top.split())
    text = _loop(tmp_path, "run", "--help", COLUMNS="80", TERM="dumb").stdout
    assert "…" not in text, text
    flat = " ".join(text.replace("│", " ").split())
    assert "Allow unsandboxed local exec: seats." in flat
    assert "loop kit --llms" in flat and "contract.toml param (not with --from)" in flat


# ------------------------------------------------------------------ v0.2.8 audit regressions


async def test_live_stop_at_action_zero_always_pauses_before_any_seat_acts() -> None:
    # Regression: the boundary used to be checked in wait(), which starts *after* the barrier
    # lifts, so a fast seat could act first and `--stop-at action=0` was silently skipped.
    Pit = _pit()
    seats = tuple(f"seat_{i}" for i in range(4))
    for seed in range(12):
        log: list[Event] = []
        out = await run_trial(Pit(), _trial({}, seed, seats), dict.fromkeys(seats, random_seat),
                              log.append, stop_at=("action", 0))
        assert (out.status, out.metrics) == ("paused", {"action": 0}), (seed, out)
        assert not [e for e in log if e.kind in ("shout", "cancel", "trade")], seed


async def test_live_outcome_landing_as_the_clock_expires_is_kept_not_overwritten() -> None:
    # Regression: if on_action's Outcome and the duration_s timer landed in the same loop
    # iteration, the waiter was cancelled anyway and on_timeout replaced the real Outcome.
    import random

    from loop.core import EnvContext

    class Bell(Floor):
        duration_s = 0.01

        def on_action(self, state: Any, seat_id: str, action: Any, rng: Any, emit: Any) -> Any:
            return Outcome("completed", None, {"rang": 1})

    env, timeouts = Bell(), []
    env.on_timeout = lambda *a: timeouts.append(a) or Outcome("completed", None, {"late": 1})
    ctx = EnvContext(_trial(), lambda *a, **k: None, lambda s, k: random.Random(0))
    await env.start(ctx)
    waiter = asyncio.ensure_future(env.wait(ctx))
    await asyncio.sleep(0)  # the waiter now awaits the floor
    asyncio.get_running_loop().call_soon(env._accept, "a", Tap())
    time.sleep(0.05)  # the clock is overdue: its callback runs right after the action lands
    out = await waiter
    assert out.metrics == {"rang": 1} and not timeouts, out
    assert not env.awaiting("a") and not env.awaiting("b")


def test_pit_conserves_nine_cards_per_commodity_through_random_play() -> None:
    import random
    env, state = _table({})
    env.seat_ids = tuple(f"seat_{i}" for i in range(4))
    for seed in range(20):
        rng, emit = random.Random(seed), _Emit()
        hands = {s: dict.fromkeys(("wheat", "corn", "oats", "barley"), 0) for s in env.seat_ids}
        deck = [c for c in hands["seat_0"] for _ in range(9)]
        rng.shuffle(deck)
        for i, card in enumerate(deck):
            hands[f"seat_{i // 9}"][card] += 1
        state = env.State(hands=hands)
        for _ in range(200):
            seat, n = rng.choice(env.seat_ids), rng.randint(1, 4)
            _act(env, state, seat, "bid", emit, count=n, commodity=rng.choice(list(hands[seat])))
            for c in hands["seat_0"]:
                assert sum(h[c] for h in state.hands.values()) == 9, (seed, c)
            assert all(sum(h.values()) == 9 and min(h.values()) >= 0
                       for h in state.hands.values())
        public = [e for e in emit.log if e[2] == "public"]
        assert all(set(d) <= {"seat", "count", "seats"} for _, d, _ in public), public[:3]


def test_llms_txt_rl_snippet_runs_verbatim_against_a_stub_vllm(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import httpx

    import loop.rl
    block = next(b for b in re.findall(r"```python\n(.*?)```", (ROOT / "llms.txt").read_text(),
                                       re.S) if "make_rl_seat" in b)
    calls: list[str] = []
    moves = [f"bid {json.dumps({'count': 1, 'commodity': c})}"
             for c in ("wheat", "corn", "oats", "barley")]

    def vllm(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        body = json.loads(request.content)
        text = moves[len(calls) % 4]
        ids = [ord(ch) for ch in text]
        return httpx.Response(200, json={"model": body["model"], "choices": [{
            "text": text, "token_ids": ids, "prompt_token_ids": body["prompt"],
            "logprobs": {"token_logprobs": [-0.5] * len(ids)}}]})

    class Tok:
        def encode(self, text: str) -> list[int]:
            return [ord(ch) for ch in text]

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: Tok())
    monkeypatch.setitem(sys.modules, "transformers", fake)
    real = loop.rl.make_rl_seat
    monkeypatch.setattr(loop.rl, "make_rl_seat", lambda *a, **kw: real(
        *a, transport=httpx.MockTransport(vllm), **kw))
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "pit.py").write_text(PIT_PATH.read_text())
    monkeypatch.chdir(tmp_path)
    scope: dict[str, Any] = {}
    exec(compile(block, "llms.txt", "exec"), scope)
    rows = scope["rows"]
    assert calls and all(u == "http://localhost:8000/v1/completions" for u in calls)
    assert len(rows) == 8 and all(r["status"] == "completed" for r in rows), rows[0]
    for row in rows:
        assert row["terminal_reward"] == float(row["metrics"]["best_suit_seat_0"])
        assert list(row["seats"]) == ["seat_0"] and row["turns"]
        assert {"prompt_ids", "completion_ids", "logprobs", "action_ids"} <= set(row["turns"][0])
        assert any(t["action_ids"] for t in row["turns"])
