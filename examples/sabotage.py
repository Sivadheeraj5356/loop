"""Sabotage — Many-vs-Many hidden-team social deduction contract (3 Loyalists vs 2 Saboteurs).

Terminology: in `loop`, executable multi-agent games/mechanisms are **contracts** (never "sims"
or "simulations"). Each run executes sealed **trials** across **seats** with lens-enforced privacy.

Showcases team-vs-team social play on `loop`:
- 5 seats (`seat_0`..`seat_4`, public role `"member"`): 3 **Loyalists** vs 2 **Saboteurs** dealt
  secretly via `vis=(seat,)` (never leaked in `SeatSpec.role`). Zero player elimination.
- **PublicBoard** (`free_text = True`): open floor for team pitches, accusations, and voting.
- **PrivateDMs**: secret backchannel scoped strictly between the 2 Saboteurs (`vis=(s1, s2)`).
- Best of 5 missions (sizes 2, 3, 2, 3, 3): `propose` (current leader) -> `vote` (all 5 seats;
  strict majority approves; 5 consecutive rejections = Saboteurs win) -> `execute` (mission team
  secretly plays `sabotage=False|True`; Loyalists must play `False`). Public log reveals only the
  anonymous sabotage count (1+ sabotages fails the mission). First team to 3 mission wins wins.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, PrivateDMs, PublicBoard, TickKit, TickState

SeatId = Literal["seat_0", "seat_1", "seat_2", "seat_3", "seat_4"]
SEATS: tuple[SeatId, ...] = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
MISSION_SIZES = (2, 3, 2, 3, 3)
MAX_REJECTS = 5
RULES = (
    "Sabotage (3 Loyalists vs 2 Saboteurs, 5 seats, no elimination): best of 5 missions with team "
    "sizes (2, 3, 2, 3, 3). Phase 1 'propose': current leader calls `propose` with `mission_size` "
    "distinct seats and an optional public message. Phase 2 'vote': all 5 seats call `vote` "
    "(`approve`: true/false + public message); strict majority (>=3) approves, while 5 consecutive "
    "rejections hand victory to Saboteurs. Phase 3 'execute': approved mission members call "
    "`execute` (`sabotage`: Loyalists MUST pass false; Saboteurs choose true/false). Any sabotage "
    "fails the mission (count is public, identities stay hidden). Saboteurs may set `ally_whisper`"
    " on propose/vote to privately message their partner. First team to 3 mission wins wins."
)


class Propose(Action):
    """Phase 'propose' (leader only): nominate `mission_size` distinct seats for the mission."""

    team: list[SeatId] = Field(
        min_length=2, max_length=3,
        description="Distinct seat IDs matching the current mission_size (2 or 3).")
    message: str = Field(
        default="", max_length=280, description="Public pitch posted to the discussion board.")
    ally_whisper: str = Field(
        default="", max_length=280,
        description="Saboteurs only: private DM to your secret saboteur partner.")


class Vote(Action):
    """Phase 'vote' (all 5 seats): debate publicly and vote approve/reject on the proposed team."""

    approve: bool = Field(description="True to approve the proposed mission team; False to reject.")
    message: str = Field(
        default="", max_length=280, description="Public statement posted to the discussion board.")
    ally_whisper: str = Field(
        default="", max_length=280,
        description="Saboteurs only: private DM to your secret saboteur partner.")


class Execute(Action):
    """Phase 'execute' (mission team only): play Succeed (False) or Sabotage (True)."""

    sabotage: bool = Field(
        default=False,
        description="False to succeed (required for Loyalists); True to sabotage (Saboteurs only).")


class SabotageState(TickState):
    """JSON-serializable match state saved on `--stop-at` pause."""

    saboteurs: list[str] = []
    mission_idx: int = 0
    loyalist_score: int = 0
    saboteur_score: int = 0
    leader_idx: int = 0
    reject_streak: int = 0
    phase: Literal["propose", "vote", "execute"] = "propose"
    proposed_team: list[str] = []
    rejected_proposals: int = 0
    saboteur_dms: int = 0


def _validate_params(params: dict[str, Any]) -> None:
    if "seats" in params:
        n = params["seats"]
        if isinstance(n, bool) or not isinstance(n, int) or n != 5:
            raise ValueError(f"Sabotage requires exactly 5 seats, got {n!r}")


class Sabotage(TickKit):
    name = "sabotage"
    actions = (Propose, Vote, Execute)
    State = SabotageState
    free_text = True  # enables PublicBoard open debate and Saboteur PrivateDMs

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        _validate_params(params)
        # SeatSpec.role is strictly PUBLIC; secret teams are dealt privately via vis=(seat,).
        return tuple(SeatSpec(s, "member") for s in SEATS)

    def setup(self, ctx: Any) -> SabotageState:
        _validate_params(ctx.trial.params)
        rng = ctx.rng("nature", "teams")
        saboteurs = sorted(rng.sample(list(SEATS), 2))
        leader_idx = rng.randrange(len(SEATS))
        self.board = PublicBoard("free")
        self.dms = PrivateDMs({saboteurs[0]: [saboteurs[1]], saboteurs[1]: [saboteurs[0]]})
        return SabotageState(saboteurs=saboteurs, leader_idx=leader_idx)

    def opening(self, state: SabotageState, emit: Any) -> None:
        """Emit live public mission state and each seat's secret team card (safe on `--from`)."""
        # Re-bind Saboteur DM topology from restored state (PrivateDMs is stateless on resume).
        s0, s1 = state.saboteurs
        self.dms = PrivateDMs({s0: [s1], s1: [s0]})
        sabs = set(state.saboteurs)
        emit("table.open", {
            "mission": state.mission_idx + 1, "mission_size": MISSION_SIZES[state.mission_idx],
            "mission_sizes": list(MISSION_SIZES), "phase": state.phase,
            "leader": SEATS[state.leader_idx], "proposed_team": list(state.proposed_team),
            "loyalist_score": state.loyalist_score, "saboteur_score": state.saboteur_score,
            "reject_streak": state.reject_streak, "max_rejects": MAX_REJECTS, "rules": RULES,
        })
        emit("nature.teams", {"saboteurs": list(state.saboteurs)}, vis="kernel")
        for post in self.board.posts:  # replay prior debate when resuming mid-match
            emit("board.post", dict(post), seat=post.get("seat"))
        for seat in SEATS:
            if seat in sabs:
                ally = next(s for s in state.saboteurs if s != seat)
                emit("private.team", {"team": "saboteur", "ally": ally}, vis=(seat,), seat=seat)
            else:
                emit("private.team", {"team": "loyalist"}, vis=(seat,), seat=seat)

    def active(self, state: SabotageState) -> tuple[str, ...]:
        if state.phase == "propose":
            return (SEATS[state.leader_idx],)
        if state.phase == "execute":
            return tuple(state.proposed_team)
        return SEATS

    def legal(self, state: SabotageState, seat_id: str, action: Action) -> str | None:
        expected = {"propose": Propose, "vote": Vote, "execute": Execute}[state.phase]
        if not isinstance(action, expected):
            return f"current phase is '{state.phase}'; call '{expected.__name__.lower()}'"
        if isinstance(action, Propose):
            need = MISSION_SIZES[state.mission_idx]
            if len(action.team) != need or len(set(action.team)) != need:
                return f"mission {state.mission_idx + 1} requires {need} distinct seats"
        if isinstance(action, Execute) and action.sabotage and seat_id not in state.saboteurs:
            return "loyalists must play sabotage=False"
        return None

    def _comms(self, state: SabotageState, seat: str, msg: str, whisper: str, emit: Any) -> None:
        if msg.strip():
            self.board.post(emit, seat, msg.strip())
        if whisper.strip() and seat in state.saboteurs:
            ally = next(s for s in state.saboteurs if s != seat)
            self.dms.send(emit, seat, ally, whisper.strip())
            state.saboteur_dms += 1

    def step(
        self, state: SabotageState, actions: dict[str, Action], rng: Any, emit: Any
    ) -> Outcome | None:
        if state.phase == "propose":
            return self._step_propose(state, actions, emit)
        if state.phase == "vote":
            return self._step_vote(state, actions, emit)
        return self._step_execute(state, actions, emit)

    def _step_propose(
        self, state: SabotageState, actions: dict[str, Action], emit: Any
    ) -> Outcome | None:
        leader = SEATS[state.leader_idx]
        move = actions[leader]
        assert isinstance(move, Propose)
        self._comms(state, leader, move.message, move.ally_whisper, emit)
        state.proposed_team = sorted(move.team)
        state.phase = "vote"
        emit("proposal", {
            "mission": state.mission_idx + 1, "leader": leader,
            "team": list(state.proposed_team), "reject_streak": state.reject_streak,
        })
        return None

    def _step_vote(
        self, state: SabotageState, actions: dict[str, Action], emit: Any
    ) -> Outcome | None:
        tallies: dict[str, bool] = {}
        for seat in SEATS:
            move = actions[seat]
            assert isinstance(move, Vote)
            self._comms(state, seat, move.message, move.ally_whisper, emit)
            tallies[seat] = move.approve
        approvals = sum(tallies.values())
        passed = approvals > len(SEATS) // 2
        emit("votes", {
            "mission": state.mission_idx + 1, "team": list(state.proposed_team),
            "votes": tallies, "approvals": approvals, "approved": passed,
        })
        if passed:
            state.reject_streak = 0
            state.phase = "execute"
            return None
        state.reject_streak += 1
        state.rejected_proposals += 1
        state.proposed_team = []
        state.leader_idx = (state.leader_idx + 1) % len(SEATS)
        state.phase = "propose"
        if state.reject_streak >= MAX_REJECTS:
            return self._finish(state, "saboteurs", "5_consecutive_rejections", emit)
        emit("phase.next", {
            "mission": state.mission_idx + 1, "mission_size": MISSION_SIZES[state.mission_idx],
            "leader": SEATS[state.leader_idx], "reject_streak": state.reject_streak,
        })
        return None

    def _step_execute(
        self, state: SabotageState, actions: dict[str, Action], emit: Any
    ) -> Outcome | None:
        cards = {s: bool(getattr(actions[s], "sabotage", False)) for s in state.proposed_team}
        sabotages = sum(cards.values())
        failed = sabotages >= 1
        if failed:
            state.saboteur_score += 1
        else:
            state.loyalist_score += 1
        emit("mission.result", {
            "mission": state.mission_idx + 1, "team": list(state.proposed_team),
            "sabotage_count": sabotages, "outcome": "sabotaged" if failed else "succeeded",
            "loyalist_score": state.loyalist_score, "saboteur_score": state.saboteur_score,
        })
        emit("mission.audit", {"mission": state.mission_idx + 1, "cards": cards}, vis="kernel")
        if state.loyalist_score >= 3:
            return self._finish(state, "loyalists", "3_missions_succeeded", emit)
        if state.saboteur_score >= 3:
            return self._finish(state, "saboteurs", "3_missions_sabotaged", emit)
        state.mission_idx += 1
        state.leader_idx = (state.leader_idx + 1) % len(SEATS)
        state.proposed_team = []
        state.phase = "propose"
        emit("phase.next", {
            "mission": state.mission_idx + 1, "mission_size": MISSION_SIZES[state.mission_idx],
            "leader": SEATS[state.leader_idx], "reject_streak": state.reject_streak,
        })
        return None

    def _finish(
        self, state: SabotageState, winner: str, cause: str, emit: Any
    ) -> Outcome:
        sabs = set(state.saboteurs)
        emit("match.settled", {
            "winner": winner, "cause": cause, "saboteurs": list(state.saboteurs),
            "loyalist_score": state.loyalist_score, "saboteur_score": state.saboteur_score,
        })
        won = {
            f"won_{s}": float((s in sabs) if winner == "saboteurs" else (s not in sabs))
            for s in SEATS
        }
        return Outcome("completed", None, {
            "loyalists_won": float(winner == "loyalists"),
            "saboteurs_won": float(winner == "saboteurs"),
            "loyalist_score": state.loyalist_score,
            "saboteur_score": state.saboteur_score,
            "missions_played": state.loyalist_score + state.saboteur_score,
            "rejected_proposals": state.rejected_proposals,
            "saboteur_dms": state.saboteur_dms,
            **won,
        })
