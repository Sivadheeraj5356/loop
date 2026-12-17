"""Pandemic — Many-vs-World cooperative outbreak-control contract (4 specialists vs 3 diseases).

Inspired by Matt Leacock's Pandemic. `[params]`: `max_rounds = 12`, `outbreak_limit = 6`,
`cube_supply = 16`, `actions_per_round = 2`, `difficulty = "normal" | "hard"` (hard: 4 epidemics).
- 4 public specialists start at the `atlanta` lab: `seat_0` medic (treat clears ALL cubes,
  auto-clears cured strains where they stand), `seat_1` scientist (cures with 3 cards, not 4),
  `seat_2` researcher (shares ANY card), `seat_3` dispatcher (travels straight to any teammate).
- 12 linked cities, 4 per strain (`yellow`, `blue`, `red`). A round = `actions_per_round` ticks
  (each seat acts once per tick in seeded random order, + optional board post), then each seat
  draws 1 card (an epidemic raises the infection rate, puts 3 cubes on the bottom infection card,
  then reshuffles the infection discards on top), then `infection_rate` cities get 1 cube.
- A 4th cube is an outbreak: +1 cube to every neighbour, chaining, each city at most once.
- Hands are private (`vis=(seat,)`): coordinate on the board to meet up, `share`, and `cure`.
- WIN: all 3 strains cured. LOSE: outbreak limit, cube shortage, empty player deck, round limit."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, ContractState, PublicBoard, TurnContract

CITIES = {"miami": "yellow", "mexico_city": "yellow", "lima": "yellow", "sao_paulo": "yellow",
          "new_york": "blue", "atlanta": "blue", "london": "blue", "paris": "blue",
          "tokyo": "red", "seoul": "red", "bangkok": "red", "sydney": "red"}
City = Literal["miami", "mexico_city", "lima", "sao_paulo", "new_york", "atlanta",
               "london", "paris", "tokyo", "seoul", "bangkok", "sydney"]
LINKS = [p.split("-") for p in (
    "miami-mexico_city miami-lima lima-sao_paulo sao_paulo-mexico_city mexico_city-atlanta "
    "mexico_city-new_york atlanta-new_york atlanta-london london-paris new_york-paris "
    "new_york-tokyo paris-seoul tokyo-seoul tokyo-bangkok bangkok-sydney sydney-sao_paulo "
    "sydney-lima").split()]
NEIGHBORS = {c: sorted({x for pair in LINKS if c in pair for x in pair} - {c}) for c in CITIES}
STRAINS, SEATS = ("yellow", "blue", "red"), ("seat_0", "seat_1", "seat_2", "seat_3")
ROLE = dict(zip(SEATS, ("medic", "scientist", "researcher", "dispatcher"), strict=True))
NEED = {"scientist": 3}  # cards per cure; everyone else needs 4
DEFAULTS = {"max_rounds": 12, "outbreak_limit": 6, "cube_supply": 16, "actions_per_round": 2}
RATES = (2, 2, 3, 3, 4)  # infection rate track, advanced by each epidemic
EPIDEMIC, START_CITY, HAND_LIMIT = "epidemic", "atlanta", 7
RULES = "Pandemic: 4 specialists race to cure 3 diseases on 12 linked cities. " + " ".join(
    __doc__[__doc__.index("4 public"):].replace("`", "").replace("- ", "").split())


class Turn(Action):
    """One specialist action + optional board post. travel: go to `city` | treat: remove `strain`
    cubes here | build_station: discard this city's card | share: give `card` to `to_seat` here
    (must name city unless researcher) | cure: discard 4 `strain` cards at lab (scientist 3)."""

    kind: Literal["travel", "treat", "build_station", "share", "cure", "pass"] = "pass"
    city: City = Field(default="atlanta", description="Destination city (travel).")
    strain: Literal["yellow", "blue", "red"] = Field(default="yellow", description="treat/cure")
    card: City = Field(default="atlanta", description="City card to give (share).")
    to_seat: Literal[SEATS] = Field(default="seat_0", description="Card receiver (share).")
    message: str = Field(default="", max_length=200, description="Optional public board post.")


class PandemicState(ContractState):
    """JSON-serializable world state saved on `--stop-at` pause."""

    cfg: dict[str, int] = dict(DEFAULTS)  # max_rounds, outbreak_limit, cube_supply, ...
    round_idx: int = 0
    cubes: dict[str, dict[str, int]] = {}  # city -> strain -> cubes (0..3)
    supply: dict[str, int] = {}  # cubes left per strain; < 0 means a strain overran the world
    labs: list[str] = [START_CITY]
    cured: list[str] = []
    pos: dict[str, str] = dict.fromkeys(SEATS, START_CITY)
    hands: dict[str, list[str]] = {}
    decks: dict[str, list[str]] = {"player": [], "infect": [], "discard": []}  # top = index 0
    stats: dict[str, int] = dict.fromkeys(("outbreaks", "epidemics_triggered", "stations_built",
                                           "cards_shared", "actions_taken", "cubes_treated"), 0)
    lost: str = ""

    @property
    def rate(self) -> int:  # infection rate: each epidemic moves one step along RATES
        return RATES[min(self.stats["epidemics_triggered"], len(RATES) - 1)]


def infect(state: PandemicState, city: str, strain: str, n: int, emit: Any) -> None:
    """Add `n` cubes; overflow past 3 outbreaks into neighbours, each city at most once."""
    queue, burst = [(city, n)], set()
    while queue:
        here, amount = queue.pop(0)
        if here in burst:
            continue
        placed = min(3 - state.cubes[here][strain], amount)
        state.cubes[here][strain] += placed
        state.supply[strain] -= placed
        if amount > placed:
            burst.add(here)
            state.stats["outbreaks"] += 1
            emit("outbreak", {"city": here, "strain": strain, "total": state.stats["outbreaks"]})
            queue.extend((nb, 1) for nb in NEIGHBORS[here])


class Pandemic(TurnContract):
    name = "pandemic"
    actions, State = (Turn,), PandemicState
    free_text = True  # enables the PublicBoard team channel

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE[s]) for s in SEATS)

    def setup(self, ctx: Any) -> PandemicState:
        p, rng = ctx.trial.params, ctx.rng("world", "setup")
        cfg = {k: p.get(k, v) for k, v in DEFAULTS.items()}
        if bad := [k for k, v in cfg.items() if type(v) is not int or v < 1]:
            raise ValueError(f"{bad} must be positive ints, got {cfg}")
        if p.get("difficulty", "normal") not in ("normal", "hard"):
            raise ValueError(f"difficulty must be 'normal' or 'hard', got {p['difficulty']!r}")
        self.board = PublicBoard("free")
        cards = rng.sample([c for c in CITIES for _ in range(4)], 4 * len(CITIES))
        hands = {s: [cards.pop() for _ in range(2)] for s in SEATS}
        piles, deck = (4 if p.get("difficulty") == "hard" else 3), []
        for i in range(piles):  # one epidemic shuffled into each equal pile of the player deck
            pile = cards[i * len(cards) // piles:(i + 1) * len(cards) // piles] + [EPIDEMIC]
            deck += rng.sample(pile, len(pile))
        state = PandemicState(
            cfg=cfg, hands=hands, supply=dict.fromkeys(STRAINS, cfg["cube_supply"]),
            cubes={c: dict.fromkeys(STRAINS, 0) for c in CITIES},
            decks={"player": deck, "infect": rng.sample(list(CITIES), len(CITIES)), "discard": []})
        for n in (3, 3, 3, 2, 2, 2, 1, 1, 1):
            self._infect_top(state, n, lambda *_, **__: None)  # opening() shows the result
        return state

    def _infect_top(self, state: PandemicState, n: int, emit: Any, bottom: bool = False) -> None:
        d = state.decks
        if not d["infect"]:  # an exhausted infection deck recycles its discards
            d["infect"], d["discard"] = d["discard"], []
        city = d["infect"].pop(-1 if bottom else 0)
        d["discard"].append(city)
        emit("infect", {"city": city, "strain": CITIES[city], "cubes": n})
        infect(state, city, CITIES[city], n, emit)

    def _public(self, state: PandemicState) -> dict[str, Any]:
        return {"round": state.round_idx + 1, **state.cfg, "positions": dict(state.pos),
                "labs": state.labs, "cured": state.cured, "max_cures": len(STRAINS),
                "cubes": {c: s for c, s in state.cubes.items() if any(s.values())},
                "supply": state.supply, "outbreaks": state.stats["outbreaks"],
                "infection_rate": state.rate, "player_deck": len(state.decks["player"]),
                "hand_sizes": {s: len(h) for s, h in state.hands.items()}}

    def _hands(self, state: PandemicState, emit: Any, *seats: str) -> None:  # all if none named
        for seat in seats or tuple(state.hands):
            emit("private.hand", {"hand": list(state.hands[seat])}, vis=(seat,), seat=seat)

    def opening(self, state: PandemicState, emit: Any) -> None:
        """Emit the live world, each seat's private hand, and replay board posts (`--from` safe)."""
        emit("pandemic.open", {**self._public(state), "tick_in_round": state.tick % state.cfg[
            "actions_per_round"], "roles": ROLE, "links": LINKS, "rules": RULES})
        self._hands(state, emit)
        emit("world.audit", {k: list(v) for k, v in state.decks.items()}, vis="kernel")
        for post in self.board.posts:
            emit("board.post", dict(post), seat=post.get("seat"))

    def legal(self, state: PandemicState, seat_id: str, m: Turn) -> str | None:
        here, hand, role = state.pos[seat_id], state.hands[seat_id], ROLE[seat_id]
        need, mates = NEED.get(role, 4), {state.pos[s] for s in SEATS if s != seat_id}
        reasons = {
            "travel": (m.city == here or not (
                m.city in NEIGHBORS[here] or (here in state.labs and m.city in state.labs)
                or (role == "dispatcher" and m.city in mates))) and f"cannot reach {m.city}",
            "treat": not state.cubes[here][m.strain] and f"no {m.strain} cubes in {here}",
            "build_station": (here in state.labs or here not in hand) and f"need {here} card",
            "share": (m.to_seat == seat_id or state.pos[m.to_seat] != here or m.card not in hand
                      or (m.card != here and role != "researcher")) and "share not possible",
            "cure": (here not in state.labs or m.strain in state.cured or sum(
                CITIES[c] == m.strain for c in hand) < need) and f"need a lab, {need} {m.strain}",
        }
        return reasons.get(m.kind) or None

    def _give(self, state: PandemicState, seat: str, card: str, emit: Any) -> None:
        state.hands[seat].append(card)
        while len(state.hands[seat]) > HAND_LIMIT:  # over the limit: discard the oldest card
            emit("discard", {"seat": seat, "card": state.hands[seat].pop(0)})

    def _treat(self, state: PandemicState, city: str, strain: str, n: int) -> int:
        n = min(n, state.cubes[city][strain])
        state.cubes[city][strain] -= n
        state.supply[strain] += n
        state.stats["cubes_treated"] += n
        return n

    def apply(self, state: PandemicState, seat: str, m: Turn, emit: Any) -> None:
        """Resolve a legal action, then the medic's passive clean-up of cured strains."""
        here, hand, info = state.pos[seat], state.hands[seat], {}
        if m.kind == "travel":
            state.pos[seat], info = m.city, {"city": m.city}
        elif m.kind == "treat":
            n = 3 if ROLE[seat] == "medic" or m.strain in state.cured else 1
            info = {"strain": m.strain, "removed": self._treat(state, here, m.strain, n)}
        elif m.kind == "build_station":
            state.labs.append(hand.pop(hand.index(here)))
            state.stats["stations_built"] += 1
        elif m.kind == "share":
            self._give(state, m.to_seat, hand.pop(hand.index(m.card)), emit)
            state.stats["cards_shared"] += 1
            info = {"to_seat": m.to_seat}
        elif m.kind == "cure":
            for card in [c for c in hand if CITIES[c] == m.strain][:NEED.get(ROLE[seat], 4)]:
                hand.remove(card)
            state.cured.append(m.strain)
            info = {"strain": m.strain}
        state.stats["actions_taken"] += m.kind != "pass"
        emit("action", {"seat": seat, "role": ROLE[seat], "kind": m.kind, "at": here, **info})
        if m.kind in ("build_station", "share", "cure"):  # the hands this action changed
            self._hands(state, emit, seat, *((m.to_seat,) if m.kind == "share" else ()))
        for strain in state.cured if ROLE[seat] == "medic" else ():
            if self._treat(state, state.pos[seat], strain, 3):
                emit("auto.clear", {"seat": seat, "city": state.pos[seat], "strain": strain})

    def step(self, state: PandemicState, actions: dict[str, Turn], rng: Any,
             emit: Any) -> Outcome | None:
        for seat, move in rng.sample(sorted(actions.items()), len(actions)):  # seeded random order
            if move.message.strip():
                self.board.post(emit, seat, move.message.strip())
            if (why := self.legal(state, seat, move)) is None:  # a teammate may have moved first
                self.apply(state, seat, move, emit)
            else:
                emit("action.void", {"seat": seat, "kind": move.kind, "reason": why})
            if len(state.cured) == len(STRAINS):
                return self._finish(state, emit)
        if (state.tick + 1) % state.cfg["actions_per_round"] == 0:
            self._end_round(state, rng, emit)
        return self._finish(state, emit) if state.lost else None

    def _draw(self, state: PandemicState, seat: str, rng: Any, emit: Any) -> None:
        card = state.decks["player"].pop(0)
        emit("draw", {"seat": seat, "epidemic": card == EPIDEMIC})
        if card != EPIDEMIC:
            self._give(state, seat, card, emit)
            return self._hands(state, emit, seat)  # the drawer's hand, right as the card lands
        state.stats["epidemics_triggered"] += 1
        self._infect_top(state, 3, emit, bottom=True)
        d = state.decks  # intensify: the shuffled discards go back on top of the infection deck
        d["infect"], d["discard"] = rng.sample(d["discard"], len(d["discard"])) + d["infect"], []

    def _end_round(self, state: PandemicState, rng: Any, emit: Any) -> None:
        for seat in SEATS:
            if not state.decks["player"]:
                state.lost = "player deck exhausted"
                return
            self._draw(state, seat, rng, emit)
        for _ in range(state.rate):
            self._infect_top(state, 1, emit)
        state.round_idx += 1
        emit("round.end", self._public(state))
        state.lost = next((why for bad, why in (
            (state.stats["outbreaks"] >= state.cfg["outbreak_limit"], "outbreak limit reached"),
            (min(state.supply.values()) < 0, "a strain ran out of cubes"),
            (state.round_idx >= state.cfg["max_rounds"], "round limit reached")) if bad), "")

    def _finish(self, state: PandemicState, emit: Any) -> Outcome:
        won = len(state.cured) == len(STRAINS)
        emit("game.over", {"team_won": won, "reason": "all strains cured" if won else state.lost,
                           **self._public(state)})
        return Outcome("completed", None, {
            "team_won": float(won), "cures_found": len(state.cured), **state.stats,
            "total_cubes": sum(sum(s.values()) for s in state.cubes.values()),
            "rounds_played": state.round_idx})
