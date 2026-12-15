"""Official Jane Street Figgie rules & end-to-end verification for `examples/figgie.py`."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

from loop.core import Trial, random_seat, redact, run_trial

ROOT = Path(__file__).resolve().parents[1]
FIGGIE = ROOT / "examples" / "figgie.py"
LOOP = Path(sys.executable).parent / "loop"


def _mod() -> Any:
    spec = importlib.util.spec_from_file_location("figgie_example_test", FIGGIE)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _trial(seed: int = 1, seats: int = 4, rounds: int = 20, **extra: Any) -> Trial:
    return Trial(
        f"t{seed}", "figgie", {"seats": seats, "rounds": rounds, **extra}, seed, "main",
        tuple((f"seat_{i}", "policy:random") for i in range(seats)),
    )


async def test_deck_distribution_matches_official_12_10_10_8_and_color_paired_goal() -> None:
    fig = _mod()
    goal_counts: dict[int, int] = {8: 0, 10: 0}
    for seed in range(60):
        env = fig.Figgie()
        events: list[Any] = []
        outcome = await run_trial(
            env, _trial(seed=seed, rounds=1),
            {f"seat_{i}": random_seat for i in range(4)}, events.append,
        )
        assert outcome.status == "completed"
        settled = next(e.data for e in events if e.kind == "round.settled")
        counts = settled["deck_counts"]
        assert sorted(counts.values()) == [8, 10, 10, 12]
        assert sum(counts.values()) == 40
        assert settled["goal_suit"] == fig.PARTNER[settled["common_suit"]]
        assert counts[settled["common_suit"]] == 12
        assert counts[settled["goal_suit"]] in (8, 10)
        goal_counts[counts[settled["goal_suit"]]] += 1
        assert outcome.metrics["total_cards"] == 40
        assert outcome.metrics["ledger_conserved"] == 1.0
    assert goal_counts[8] > 0 and goal_counts[10] > 0  # both 8-card and 10-card goal decks appear


async def test_five_player_table_antes_40_deals_8_cards_and_conserves_1750() -> None:
    fig = _mod()
    env = fig.Figgie()
    events: list[Any] = []
    outcome = await run_trial(
        env, _trial(seed=7, seats=5, rounds=12),
        {f"seat_{i}": random_seat for i in range(5)}, events.append,
    )
    assert outcome.status == "completed"
    open_ev = next(e.data for e in events if e.kind == "table.open")
    assert open_ev["ante"] == 40 and open_ev["pot"] == 200 and open_ev["seats"] == 5
    hands = [e.data["hand"] for e in events if e.kind == "private.hand"]
    assert len(hands) == 5 and all(sum(h.values()) == 8 for h in hands)
    assert outcome.metrics["total_cards"] == 40 and outcome.metrics["ledger_conserved"] == 1.0
    assert env.ledger.total() == Decimal(5 * 350)


def _scripted(moves_by_tick: list[dict[str, Any]]) -> Any:
    async def play(seat_id: str, port: Any, _rng: Any) -> None:
        cursor, tick = 0, 0
        while True:
            obs = await port.observe(seat_id, cursor, 5.0)
            cursor = obs.cursor
            if obs.status == "ended":
                return
            if obs.action_token:
                move = moves_by_tick[tick] if tick < len(moves_by_tick) else {"kind": "pass"}
                tick += 1
                ack = await port.act(seat_id, obs.action_token, "order", move)
                if ack.status != "accepted":
                    await port.act(seat_id, obs.action_token, "order", {"kind": "pass"})
    return play


async def _seller_bot(seat_id: str, port: Any, _rng: Any) -> None:
    cursor, hand, tick = 0, {}, 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        for e in obs.events:
            if e.kind == "private.hand":
                hand = e.data["hand"]
        if obs.status == "ended":
            return
        if obs.action_token:
            move = (
                {"kind": "offer", "suit": next(s for s, c in hand.items() if c > 0), "price": 12}
                if tick == 0 else {"kind": "pass"}
            )
            await port.act(seat_id, obs.action_token, "order", move)
            tick += 1


async def _buyer_bot(seat_id: str, port: Any, _rng: Any) -> None:
    cursor, offer_suit, tick = 0, None, 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        for e in obs.events:
            if e.kind == "quote" and e.data["kind"] == "offer":
                offer_suit = e.data["suit"]
        if obs.status == "ended":
            return
        if obs.action_token:
            move = (
                {"kind": "buy", "suit": offer_suit}
                if tick == 1 and offer_suit else {"kind": "pass"}
            )
            await port.act(seat_id, obs.action_token, "order", move)
            tick += 1


async def test_trade_clears_all_quotes_across_all_four_suits() -> None:
    fig = _mod()
    env = fig.Figgie()
    events: list[Any] = []
    runners = {
        "seat_0": _scripted([{"kind": "bid", "suit": "spades", "price": 5}]),
        "seat_1": _scripted([{"kind": "bid", "suit": "hearts", "price": 6}]),
        "seat_2": _seller_bot,
        "seat_3": _buyer_bot,
    }
    outcome = await run_trial(env, _trial(seed=3, rounds=3), runners, events.append)
    assert outcome.status == "completed" and outcome.metrics["trades"] == 1
    books = [e.data for e in events if e.kind == "book"]
    assert books[0]["bids"] and books[0]["offers"]  # quotes stood after tick 0
    assert books[1]["bids"] == {} and books[1]["offers"] == {}  # trade in tick 1 cleared ALL suits


def test_settlement_pays_10_per_goal_card_and_splits_majority_bonus_on_ties() -> None:
    fig = _mod()
    # Case 1: 8-card goal suit, 2-way tie at 3 cards each -> $120 bonus split $60 each + $30 = $90
    env = fig.Figgie()
    bank = {"seat_0": 300, "seat_1": 300, "seat_2": 300, "seat_3": 300, "pot": 200}
    env.ledger = fig.AtomicLedger(bank)
    st = fig.FiggieState(
        n_seats=4, rounds=1, common_suit="spades", goal_suit="clubs",
        deck_counts={"spades": 12, "clubs": 8, "hearts": 10, "diamonds": 10},
        hands={
            "seat_0": {"spades": 3, "clubs": 3, "hearts": 2, "diamonds": 2},
            "seat_1": {"spades": 3, "clubs": 3, "hearts": 2, "diamonds": 2},
            "seat_2": {"spades": 3, "clubs": 1, "hearts": 3, "diamonds": 3},
            "seat_3": {"spades": 3, "clubs": 1, "hearts": 3, "diamonds": 3},
        },
    )
    out = env._settle(st, lambda *a, **k: None)
    assert out.metrics["pnl_seat_0"] == 40.0  # 300 + 30 + 60 - 350 = +40
    assert out.metrics["pnl_seat_1"] == 40.0
    assert out.metrics["pnl_seat_2"] == -40.0  # 300 + 10 - 350 = -40
    assert out.metrics["ledger_conserved"] == 1.0 and env.ledger.balances["pot"] == Decimal(0)

    # Case 2: 10-card goal suit, 3-way tie at 3 cards each -> $100 / 3 exact 6dp symmetric split
    env2 = fig.Figgie()
    env2.ledger = fig.AtomicLedger(bank)
    st2 = fig.FiggieState(
        n_seats=4, rounds=1, common_suit="spades", goal_suit="clubs",
        deck_counts={"spades": 12, "clubs": 10, "hearts": 10, "diamonds": 8},
        hands={
            "seat_0": {"spades": 3, "clubs": 3, "hearts": 2, "diamonds": 2},
            "seat_1": {"spades": 3, "clubs": 3, "hearts": 2, "diamonds": 2},
            "seat_2": {"spades": 3, "clubs": 3, "hearts": 2, "diamonds": 2},
            "seat_3": {"spades": 3, "clubs": 1, "hearts": 4, "diamonds": 2},
        },
    )
    out2 = env2._settle(st2, lambda *a, **k: None)
    assert out2.metrics["ledger_conserved"] == 1.0
    assert out2.metrics["pnl_seat_0"] == out2.metrics["pnl_seat_1"] == out2.metrics["pnl_seat_2"]
    assert env2.ledger.total() == Decimal(1400)


async def test_private_hands_stay_hidden_and_resume_emits_live_state() -> None:
    fig = _mod()
    events: list[Any] = []
    saved: list[dict[str, Any]] = []
    paused = await run_trial(
        fig.Figgie(), _trial(seed=42, rounds=6),
        {f"seat_{i}": random_seat for i in range(4)}, events.append,
        stop_at=("tick", 2), on_pause=saved.append,
    )
    assert paused.status == "paused" and saved
    pub = redact(events, "public")
    assert not any(e.kind in ("private.hand", "hand.update", "nature.audit") for e in pub)
    s0 = redact(events, "seat:seat_0")
    assert all(e.seat == "seat_0" for e in s0 if e.kind in ("private.hand", "hand.update"))

    resumed_events: list[Any] = []
    done = await run_trial(
        fig.Figgie(), _trial(seed=99, rounds=6),
        {f"seat_{i}": random_seat for i in range(4)}, resumed_events.append,
        initial_state=saved[0],
    )
    assert done.status == "completed" and done.metrics["ledger_conserved"] == 1.0
    resumed_open = next(e.data for e in resumed_events if e.kind == "table.open")
    assert resumed_open["round"] == 2
    assert resumed_open["bids"] == saved[0]["state"]["bids"]


def test_figgie_runs_cleanly_via_cli_with_params_and_zero_sim_wording(tmp_path: Path) -> None:
    proc = subprocess.run(
        [str(LOOP), "run", str(FIGGIE), "-s", "4@policy:random", "--seed", "42", "--quiet"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert proc.returncode == 0
    (job,) = list((tmp_path / "runs").iterdir())
    res = json.loads((job / "trial-000" / "result.json").read_text())
    assert res["status"] == "completed" and res["metrics"]["ledger_conserved"] == 1.0
    assert res["metrics"]["total_cards"] == 40
    # Guard against accidental "sim" / "simulation" drift in Figgie's runtime events
    ev_text = (job / "trial-000" / "events.jsonl").read_text().lower()
    assert "simulation" not in ev_text
    assert "goal suit" in ev_text and "$10" in ev_text  # LLM rules briefing emitted on table.open


def test_buy_and_sell_reject_empty_book_and_never_fill_post_clear_adverse_quote() -> None:
    fig = _mod()
    env = fig.Figgie()
    bank = {"seat_0": 300, "seat_1": 300, "seat_2": 300, "seat_3": 300, "pot": 200}
    env.ledger = fig.AtomicLedger(bank)
    st = fig.FiggieState(
        n_seats=4, rounds=5, common_suit="spades", goal_suit="clubs",
        deck_counts={"spades": 12, "clubs": 10, "hearts": 10, "diamonds": 8},
        hands={
            s: {"spades": 3, "clubs": 2, "hearts": 3, "diamonds": 2}
            for s in bank if s != "pot"
        },
        bids={"hearts": ["seat_0", 12]}, offers={"spades": ["seat_2", 5]},
    )
    # Empty-book / self-quote checks in legal()
    assert env.legal(st, "seat_1", fig.Order(kind="buy", suit="clubs")) is not None
    assert env.legal(st, "seat_2", fig.Order(kind="buy", suit="spades")) is not None
    assert env.legal(st, "seat_0", fig.Order(kind="sell", suit="hearts")) is not None
    assert env.legal(st, "seat_1", fig.Order(kind="sell", suit="clubs")) is not None
    assert env.legal(st, "seat_1", fig.Order(kind="buy", suit="spades")) is None

    # Simulate worst-case intra-tick shuffle: seat_2 sells hearts (clears $5 spades ask),
    # seat_3 posts $199 spades ask, seat_1's buy spades MUST NOT fill at $199.
    class _FixedRng:
        def shuffle(self, seq: list[str]) -> None:
            seq[:] = ["seat_2", "seat_3", "seat_1", "seat_0"]

    emitted: list[tuple[str, dict[str, Any]]] = []
    actions = {
        "seat_0": fig.Order(kind="pass"),
        "seat_1": fig.Order(kind="buy", suit="spades"),
        "seat_2": fig.Order(kind="sell", suit="hearts"),
        "seat_3": fig.Order(kind="offer", suit="spades", price=199),
    }
    env.step(st, actions, _FixedRng(), lambda k, d, **kw: emitted.append((k, d)))
    trades = [d for k, d in emitted if k == "trade"]
    assert len(trades) == 1 and trades[0]["suit"] == "hearts"
    assert env.ledger.balances["seat_1"] == Decimal(300)  # never ambushed at $199
    assert st.offers["spades"] == ["seat_3", 199]


def test_config_rejects_float_seats_and_init_guards_existing_files(tmp_path: Path) -> None:
    fig = _mod()
    try:
        fig.Figgie().seats({"seats": 4.0})
    except ValueError as exc:
        assert "seats=4 or seats=5" in str(exc)
    else:
        raise AssertionError("expected ValueError for float seats=4.0")

    # 5-seat TOML [params] override end-to-end
    proj = tmp_path / "five_seat"
    subprocess.run([str(LOOP), "init", str(proj)], check=True, capture_output=True)
    toml = (proj / "contract.toml").read_text()
    toml = toml.replace("# [params]\n# seats = 4", "[params]\nseats = 5")
    (proj / "contract.toml").write_text(toml)
    subprocess.run(
        [str(LOOP), "run", str(proj), "-s", "5@policy:random", "--seed", "3", "--quiet"],
        cwd=tmp_path, check=True, capture_output=True,
    )
    (job,) = list((tmp_path / "runs").iterdir())
    res = json.loads((job / "trial-000" / "result.json").read_text())
    assert res["status"] == "completed" and "pnl_seat_4" in res["metrics"]

    # init refuses existing regular file and refuses overwriting existing contract.toml
    blocker = tmp_path / "regular_file"
    blocker.write_text("keep")
    bad_file = subprocess.run([str(LOOP), "init", str(blocker)], capture_output=True, text=True)
    assert bad_file.returncode == 2 and blocker.read_text() == "keep"

    partial = tmp_path / "has_toml"
    partial.mkdir()
    (partial / "contract.toml").write_text("# mine\n")
    bad_toml = subprocess.run([str(LOOP), "init", str(partial)], capture_output=True, text=True)
    assert bad_toml.returncode == 2 and (partial / "contract.toml").read_text() == "# mine\n"
