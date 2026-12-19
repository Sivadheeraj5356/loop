"""Mafia — classic Many-vs-Many hidden-team social deduction contract (Town vs Mafia).

`[params]`: `seats = 6..9` (default 7), `max_days = 8`, `max_debate_rounds = 4`, `max_vote_rounds
= 3`. Secret roles (`vis=(seat,)`): 2 Mafia (share a `PrivateDMs` channel), 1 Doctor, 1 Detective,
rest Villagers. `night`: kill/save/investigate (Villagers sleep). `debate`: `PublicBoard("free")`
until `call_vote=True` or `max_debate_rounds`. `vote`: strict majority eliminates, else revote up
to `max_vote_rounds`. Town wins with 0 Mafia; Mafia wins at parity; `max_days` = draw."""
from __future__ import annotations

from collections import Counter
from typing import Any, Literal

from pydantic import Field

from loop.core import ActionSpec, Outcome, SeatSpec
from loop.kit import Action, ContractState, PrivateDMs, PublicBoard, TurnContract

SeatId = Literal[
    "seat_0", "seat_1", "seat_2", "seat_3", "seat_4", "seat_5", "seat_6", "seat_7", "seat_8"]


def _rules(n: int, max_days: int, max_debate: int, max_vote: int) -> str:
    return (
        f"Mafia: {n} players with secret roles: 2 Mafia, 1 Doctor, 1 Detective, {n - 4} Villagers."
        " Mafia know each other and may whisper privately. Each night Mafia kill one living "
        "non-Mafia player, Doctor protects one living player (self allowed), and Detective learns "
        "if another living player is Mafia or Town. At dawn the death and role are revealed (or "
        "nobody died if saved). Each day is an open debate: living players speak once per round "
        f"until someone calls a vote (call_vote=True, at most {max_debate} round(s)). Then all "
        f"vote for a living player or abstain: strict majority (initially {n // 2 + 1} of {n}) "
        f"eliminates and reveals their role; else everyone revotes up to {max_vote} ballot(s). "
        f"Town wins with 0 Mafia; Mafia wins at parity; no winner after {max_days} day(s) is a "
        "draw.")
RULES = _rules(7, 8, 4, 3)


class Kill(Action):
    """Night (Mafia only): choose a living non-Mafia player to kill; optionally whisper."""
    target: SeatId = Field(description="Living non-Mafia seat id to kill.")
    whisper: str = Field(default="", max_length=280, description="Optional DM to your partner.")

class Save(Action):
    """Night (Doctor only): protect one living player (yourself allowed) from tonight's kill."""
    target: SeatId = Field(description="Living seat id to protect (yourself allowed).")

class Investigate(Action):
    """Night (Detective only): learn whether another living player is 'mafia' or 'town'."""
    target: SeatId = Field(description="Another living seat id to investigate.")

class Speak(Action):
    """Day debate (living players): post one public statement; optionally call the vote."""
    message: str = Field(min_length=1, max_length=280, description="Your public statement.")
    call_vote: bool = Field(default=False, description="Set call_vote=True to call a vote.")

class Vote(Action):
    """Day vote (living players): vote to eliminate a living player, or 'abstain'."""
    target: SeatId | Literal["abstain"] = Field(description="Living seat to oust, or 'abstain'.")
    reason: str = Field(default="", max_length=200, description="Optional short public reason.")


Acts = dict[str, Action]
NIGHT_TOOLS = {"mafia": (Kill,), "doctor": (Save,), "detective": (Investigate,)}


class MafiaState(ContractState):
    """JSON-serializable game state saved on `--stop-at` pause."""
    max_days: int = 8
    max_debate_rounds: int = 4
    max_vote_rounds: int = 3
    debate_round: int = 1  # 1-based round of today's debate
    vote_round: int = 1  # 1-based ballot of today's vote
    roles: dict[str, str] = {}
    alive: list[str] = []
    graveyard: dict[str, str] = {}  # dead seat -> publicly revealed role
    phase: Literal["night", "debate", "vote"] = "night"
    day: int = 1
    investigations: list[list[str]] = []  # Detective's private [target, alignment] receipts
    doctor_saves: int = 0
    detective_hits: int = 0
    mafia_dms: int = 0


LIMITS = {"max_days": 8, "max_debate_rounds": 4, "max_vote_rounds": 3}


def _config(params: dict[str, Any]) -> tuple[int, dict[str, int]]:
    n, limits = params.get("seats", 7), {k: params.get(k, v) for k, v in LIMITS.items()}
    if isinstance(n, bool) or not isinstance(n, int) or not 6 <= n <= 9:
        raise ValueError(f"Mafia requires seats between 6 and 9, got {n!r}")
    for key, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive int, got {value!r}")
    return n, limits


def _side(role: str) -> str:
    return "mafia" if role == "mafia" else "town"


def _living(state: MafiaState, side: str) -> list[str]:
    return [s for s in state.alive if _side(state.roles[s]) == side]


class Mafia(TurnContract):
    name = "mafia"
    actions = (Kill, Save, Investigate, Speak, Vote)
    State = MafiaState
    free_text = True  # enables the PublicBoard day debate and the Mafia-only PrivateDMs

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        n, _ = _config(params)
        return tuple(SeatSpec(f"seat_{i}", "player") for i in range(n))  # public: never a role

    def setup(self, ctx: Any) -> MafiaState:
        n, limits = _config(ctx.trial.params)
        seats = [f"seat_{i}" for i in range(n)]
        dealt = ["mafia", "mafia", "doctor", "detective"] + ["villager"] * (n - 4)
        ctx.rng("nature", "roles").shuffle(dealt)
        self.board, self.dms = PublicBoard("free"), PrivateDMs()  # Mafia-only once opening() runs
        return MafiaState(**limits, roles=dict(zip(seats, dealt, strict=True)), alive=seats)

    def opening(self, state: MafiaState, emit: Any) -> None:
        """Emit live public table state and each seat's secret role card (safe on `--from`)."""
        mafia = sorted(s for s, r in state.roles.items() if r == "mafia")
        self.dms = PrivateDMs({m: [p for p in mafia if p != m] for m in mafia})
        emit("table.open", {
            "day": state.day, "phase": state.phase, "seats": len(state.roles),
            "rules": _rules(len(state.roles), state.max_days, state.max_debate_rounds,
                            state.max_vote_rounds),
            "max_days": state.max_days, "max_debate_rounds": state.max_debate_rounds,
            "max_vote_rounds": state.max_vote_rounds, "alive": state.alive,
            "graveyard": state.graveyard})
        emit("nature.roles", {"roles": dict(state.roles)}, vis="kernel")
        for post in self.board.posts:  # replay earlier debate when resuming mid-game
            emit("board.post", dict(post), seat=post.get("seat"))
        for seat, role in state.roles.items():
            card: dict[str, Any] = {"role": role, "alignment": _side(role)}
            if role == "mafia":
                card["partners"] = [m for m in mafia if m != seat]
            if role == "detective":
                card["investigations"] = [list(r) for r in state.investigations]
            emit("private.role", card, vis=(seat,), seat=seat)

    def active(self, state: MafiaState) -> tuple[str, ...]:
        return tuple(state.alive)

    def phase_actions(self, state: MafiaState, seat_id: str) -> tuple[type[Action], ...]:
        if seat_id not in state.alive:
            return ()
        if state.phase == "night":
            return NIGHT_TOOLS.get(state.roles[seat_id], ())
        return (Speak,) if state.phase == "debate" else (Vote,)

    def _narrow(self, specs: tuple[ActionSpec, ...]) -> tuple[ActionSpec, ...]:
        if not hasattr(self, "state"):
            return specs
        seats = sorted(self.state.roles)
        def fix(s: ActionSpec) -> ActionSpec:
            p = dict(s.json_schema.get("properties", {}))
            if "target" not in p:
                return s
            t = p["target"]
            p["target"] = {"type": "string", "enum": [*seats, "abstain"] if s.name == "vote"
                           else seats, "description": t.get("description", "")}
            return ActionSpec(s.name, s.description, {**s.json_schema, "properties": p})
        return tuple(fix(s) for s in specs)
    def catalog(self) -> tuple[ActionSpec, ...]:
        return self._narrow(super().catalog())
    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        return self._narrow(super().action_specs(seat_id))

    def legal(self, state: MafiaState, seat_id: str, action: Action) -> str | None:
        target = getattr(action, "target", "abstain")
        if target != "abstain" and target not in state.alive:
            return f"{target} is not a living player"
        if isinstance(action, Kill) and state.roles[target] == "mafia":
            return "the Mafia cannot kill one of their own"
        if isinstance(action, Investigate | Vote) and target == seat_id:
            return f"you cannot {type(action).__name__.lower()} yourself"
        return None

    def step(self, state: MafiaState, actions: Acts, rng: Any, emit: Any) -> Outcome | None:
        if state.phase == "night":
            return self._night(state, actions, rng, emit)
        if state.phase == "debate":
            return self._debate(state, actions, emit)
        return self._vote(state, actions, emit)

    def _debate(self, state: MafiaState, actions: Acts, emit: Any) -> None:
        for seat in sorted(actions):
            if text := getattr(actions[seat], "message", "").strip():
                self.board.post(emit, seat, text)
        callers = [s for s in sorted(actions) if getattr(actions[s], "call_vote", False)]
        if not callers and state.debate_round < state.max_debate_rounds:  # nobody called yet
            state.debate_round += 1
            emit("phase.next", {"day": state.day, "phase": "debate", "round": state.debate_round,
                                "rounds": state.max_debate_rounds, "alive": list(state.alive)})
            return
        state.phase, state.debate_round, state.vote_round = "vote", 1, 1
        emit("phase.next", {"day": state.day, "phase": "vote", "alive": list(state.alive),
                            "called_by": callers, "majority_needed": len(state.alive) // 2 + 1,
                            "vote_round": 1, "vote_rounds": state.max_vote_rounds})

    def _night(self, state: MafiaState, actions: Acts, rng: Any, emit: Any) -> Outcome | None:
        kills = {s: a for s, a in sorted(actions.items()) if isinstance(a, Kill)}
        for seat, move in kills.items():
            partners = [m for m in _living(state, "mafia") if m != seat]
            if move.whisper.strip() and partners:
                self.dms.send(emit, seat, partners[0], move.whisper.strip())
                state.mafia_dms += 1
        victim = rng.choice(sorted(k.target for k in kills.values()))  # split = seeded coin flip
        emit("mafia.target", {"day": state.day, "picks": {s: k.target for s, k in kills.items()},
                              "target": victim}, vis=tuple(kills))
        saved = next((a.target for a in actions.values() if isinstance(a, Save)), None)
        for seat, move in actions.items():
            if isinstance(move, Investigate):
                side = _side(state.roles[move.target])
                state.investigations.append([move.target, side])
                state.detective_hits += int(side == "mafia")
                emit("investigation", {"day": state.day, "target": move.target,
                                       "alignment": side}, vis=(seat,), seat=seat)
        emit("night.audit", {"day": state.day, "target": victim, "saved": saved}, vis="kernel")
        if victim == saved:
            state.doctor_saves += 1
            emit("dawn", {"day": state.day, "died": None, "alive": list(state.alive),
                          "message": "nobody died"})
        else:
            state.alive.remove(victim)
            state.graveyard[victim] = state.roles[victim]
            emit("dawn", {"day": state.day, "died": victim, "role": state.roles[victim],
                          "alive": list(state.alive),
                          "message": f"{victim} was killed in the night"})
        state.phase = "debate"
        return self._check_win(state, emit)

    def _vote(self, state: MafiaState, actions: Acts, emit: Any) -> Outcome | None:
        votes = {s: str(getattr(a, "target", "abstain")) for s, a in sorted(actions.items())}
        reasons = {s: r for s, a in sorted(actions.items())
                   if (r := getattr(a, "reason", "").strip())}
        tally = Counter(t for t in votes.values() if t != "abstain")
        needed = len(state.alive) // 2 + 1
        out = next((t for t, n in tally.items() if n >= needed), None)  # strict majority only
        revote = out is None and state.vote_round < state.max_vote_rounds
        if out:
            state.alive.remove(out)
            state.graveyard[out] = state.roles[out]
        emit("votes", {"day": state.day, "votes": votes, "reasons": reasons, "tally": dict(tally),
                       "eliminated": out, "role": state.roles[out] if out else None,
                       "majority_needed": needed, "vote_round": state.vote_round,
                       "revote": revote})
        if revote:  # no majority yet: show the tally and ballot again
            state.vote_round += 1
            return None
        state.vote_round = 1
        if outcome := self._check_win(state, emit):
            return outcome
        if state.day >= state.max_days:
            return self._finish(state, "draw", "max_days_reached", emit)
        state.day += 1
        state.phase = "night"
        emit("phase.next", {"day": state.day, "phase": "night", "alive": list(state.alive)})
        return None

    def _check_win(self, state: MafiaState, emit: Any) -> Outcome | None:
        mafia, town = len(_living(state, "mafia")), len(_living(state, "town"))
        if mafia == 0:
            return self._finish(state, "town", "all_mafia_eliminated", emit)
        if mafia >= town:
            return self._finish(state, "mafia", "mafia_reached_parity", emit)
        return None

    def _finish(self, state: MafiaState, winner: str, cause: str, emit: Any) -> Outcome:
        emit("game.over", {"winner": winner, "cause": cause, "day": state.day,
                           "roles": dict(state.roles), "alive": list(state.alive)})
        dead = [state.roles[s] for s in state.graveyard]
        score = {s: 0.5 if winner == "draw" else float(_side(r) == winner)
                 for s, r in state.roles.items()}
        return Outcome("completed", None, {
            "winner": {"town": 1.0, "mafia": 0.0, "draw": 0.5}[winner],
            "town_won": float(winner == "town"), "mafia_won": float(winner == "mafia"),
            "draw": float(winner == "draw"), "days_played": state.day,
            "mafia_eliminated": sum(r == "mafia" for r in dead),
            "town_eliminated": sum(r != "mafia" for r in dead),
            "doctor_saves": state.doctor_saves, "detective_hits": state.detective_hits,
            "mafia_dms": state.mafia_dms, "living_town": len(_living(state, "town")),
            "living_mafia": len(_living(state, "mafia")),
            **{f"survived_{s}": float(s in state.alive) for s in state.roles},
            **{f"score_{s}": score[s] for s in state.roles},
        })
