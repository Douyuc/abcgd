"""Per-game card counting, belief state tracking, and trick context analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .cards import (
    FULL_DECK_COUNTS,
    NEXT_SEAT_MAP,
    PARTNER_MAP,
    PREV_SEAT_MAP,
    RANK_POWER,
    SEATS,
    WILDCARD_CARD,
    card_rank,
)
from .rules import EvaluatedPlay, evaluate_play


@dataclass
class TrickContext:
    """Structured view of the current trick relative to our seat."""

    is_leading: bool
    target_play: EvaluatedPlay | None
    winning_seat: str | None
    partner_is_winning: bool
    partner_has_passed: bool
    next_seat: str
    partner_seat: str
    prev_seat: str
    # True if our pass immediately gives the lead to winning_seat (e.g. next_seat winning)
    pass_gives_lead_to_enemy: bool
    # True if partner still gets a turn against current winning_seat (when prev_seat led)
    partner_still_to_act: bool


@dataclass
class GameState:
    """State isolated to a single (round, stage, game_no, seat) game."""

    bucket_key: tuple[int, str, int, str]
    seat: str
    partner_seat: str
    next_seat: str
    prev_seat: str
    rem_count: dict[str, int] = field(default_factory=lambda: {s: 27 for s in SEATS})
    unknown_pool: Counter[str] = field(default_factory=lambda: Counter(FULL_DECK_COUNTS))
    played_by_seat: dict[str, list[str]] = field(default_factory=lambda: {s: [] for s in SEATS})
    finished_seats: set[str] = field(default_factory=set)
    # Track max passed key per seat & card_type to refine belief sampling
    passed_max_key: dict[tuple[str, str], tuple[int, ...]] = field(default_factory=dict)
    # Track min passed key when a seat is in endgame (<= 2 cards) to avoid feeding unplayable singles/pairs
    passed_min_endgame: dict[tuple[str, str], tuple[int, ...]] = field(default_factory=dict)
    # Track last seen hand and seq to avoid double counting
    last_hand: list[str] | None = None
    last_seq: int = -1
    initialized_hand: bool = False
    # Dedup finished players' final play so it is counted at most once
    counted_finished_seats: set[str] = field(default_factory=set)

    def update(self, req: dict) -> TrickContext:
        """Update belief state from an incoming POST /act payload and return TrickContext."""
        hand: list[str] = req["hand"]
        seq: int = int(req.get("seq", 0))
        finished_list: list[dict] = req.get("finished", [])
        current_trick: list[dict] = req.get("current_trick", [])

        # On first observation of this game, remove our initial hand from unknown_pool
        if not self.initialized_hand:
            for c in hand:
                if self.unknown_pool[c] > 0:
                    self.unknown_pool[c] -= 1
            self.rem_count[self.seat] = len(hand)
            self.last_hand = list(hand)
            self.initialized_hand = True
        else:
            # Update our own played cards from exact hand delta (handles fallback/min-card!)
            if self.last_hand is not None and seq != self.last_seq:
                delta = Counter(self.last_hand) - Counter(hand)
                for c, cnt in delta.items():
                    self.played_by_seat[self.seat].extend([c] * cnt)
            self.rem_count[self.seat] = len(hand)
            self.last_hand = list(hand)

        newly_finished = set()
        for f in finished_list:
            f_seat = f.get("seat")
            if f_seat in SEATS:
                if f_seat not in self.finished_seats:
                    newly_finished.add(f_seat)
                self.finished_seats.add(f_seat)
                self.rem_count[f_seat] = 0

        # Parse current_trick
        trick_plays: list[tuple[str, EvaluatedPlay]] = []
        trick_actions: dict[str, dict] = {}
        is_duplicate_seq = (seq != 0 and seq == self.last_seq)

        for entry in current_trick:
            e_seat = entry.get("seat")
            if e_seat not in SEATS:
                continue
            trick_actions[e_seat] = entry
            if entry.get("action") == "play" and entry.get("cards"):
                cards = entry["cards"]
                wc = entry.get("wildcard") or None
                try:
                    ev = evaluate_play(cards, wc, hand=None, enforce_straight_order=False)
                except Exception:
                    ev = None
                if ev is not None:
                    trick_plays.append((e_seat, ev))

                if not is_duplicate_seq:
                    # Do not double-count a player who already finished in an earlier turn
                    if e_seat in self.counted_finished_seats:
                        continue
                    for c in cards:
                        if self.unknown_pool[c] > 0:
                            self.unknown_pool[c] -= 1
                        self.played_by_seat[e_seat].append(c)
                    if e_seat in self.finished_seats:
                        self.rem_count[e_seat] = 0
                        self.counted_finished_seats.add(e_seat)
                    else:
                        self.rem_count[e_seat] = max(0, self.rem_count[e_seat] - len(cards))

        # Mark finished seats without a play in current_trick as counted too
        for f_seat in newly_finished:
            self.counted_finished_seats.add(f_seat)

        self.last_seq = seq

        # Determine winning play & target in current_trick
        if not trick_plays:
            return TrickContext(
                is_leading=True,
                target_play=None,
                winning_seat=None,
                partner_is_winning=False,
                partner_has_passed=False,
                next_seat=self.next_seat,
                partner_seat=self.partner_seat,
                prev_seat=self.prev_seat,
                pass_gives_lead_to_enemy=False,
                partner_still_to_act=False,
            )

        # Strongest play in current_trick is the current target
        winning_seat, target_play = max(
            trick_plays, key=lambda item: (item[1].tier, item[1].comp_key)
        )

        # Record pass signals when a seat explicitly passed against a Tier 1 play
        if target_play.tier == 1 and not is_duplicate_seq:
            for e_seat, entry in trick_actions.items():
                if entry.get("action") == "pass" and e_seat not in self.finished_seats:
                    # Only treat as a real pass if e_seat acted AFTER the trick starter
                    # i.e. if winning_seat == next_seat, partner & prev passed;
                    # if winning_seat == partner_seat, prev passed;
                    # if next_seat played earlier and partner beat them, next_seat hasn't acted yet.
                    acted_against_target = (
                        (winning_seat == self.next_seat and e_seat in (self.partner_seat, self.prev_seat))
                        or (winning_seat == self.partner_seat and e_seat == self.prev_seat)
                    )
                    if acted_against_target:
                        key = (e_seat, target_play.card_type)
                        prev_k = self.passed_max_key.get(key)
                        if prev_k is None or target_play.comp_key > prev_k:
                            self.passed_max_key[key] = target_play.comp_key
                        if self.rem_count.get(e_seat, 27) <= 2:
                            prev_min = self.passed_min_endgame.get(key)
                            if prev_min is None or target_play.comp_key < prev_min:
                                self.passed_min_endgame[key] = target_play.comp_key

        partner_entry = trick_actions.get(self.partner_seat, {})
        partner_is_winning = winning_seat == self.partner_seat

        # Did partner already pass against a play (and has no turn left before trick ends)?
        partner_has_passed = (
            winning_seat == self.next_seat
            and partner_entry.get("action") == "pass"
            and self.partner_seat not in self.finished_seats
        )
        # If prev_seat holds winning play and next_seat didn't play, partner acts after next_seat
        partner_still_to_act = (
            winning_seat == self.prev_seat
            and self.partner_seat not in self.finished_seats
            and trick_actions.get(self.next_seat, {}).get("action") != "play"
        )
        # If next_seat holds winning play, both partner & prev already passed -> our pass hands lead to next_seat
        pass_gives_lead_to_enemy = (winning_seat == self.next_seat) or (
            winning_seat == self.prev_seat and not partner_still_to_act
        )

        return TrickContext(
            is_leading=False,
            target_play=target_play,
            winning_seat=winning_seat,
            partner_is_winning=partner_is_winning,
            partner_has_passed=partner_has_passed,
            next_seat=self.next_seat,
            partner_seat=self.partner_seat,
            prev_seat=self.prev_seat,
            pass_gives_lead_to_enemy=pass_gives_lead_to_enemy,
            partner_still_to_act=partner_still_to_act,
        )

    def unseen_rank_counts(self) -> dict[str, int]:
        """Return remaining unseen card count per rank."""
        counts: dict[str, int] = {}
        for c, cnt in self.unknown_pool.items():
            if cnt > 0:
                r = card_rank(c)
                counts[r] = counts.get(r, 0) + cnt
        return counts

    def max_possible_enemy_bomb_tier(self) -> int:
        """Estimate highest bomb/SF/four-joker tier still possible in opponents' hands."""
        max_enemy_cards = max(
            self.rem_count[self.next_seat], self.rem_count[self.prev_seat]
        )
        if max_enemy_cards < 4:
            return 1
        unseen = self.unseen_rank_counts()
        h2_unseen = self.unknown_pool.get(WILDCARD_CARD, 0)

        if (
            self.unknown_pool.get("BJ", 0) == 2
            and self.unknown_pool.get("RJ", 0) == 2
            and max_enemy_cards >= 4
        ):
            return 6

        best_tier = 1
        for r, cnt in unseen.items():
            if r in ("BJ", "RJ"):
                continue
            max_sz = min(max_enemy_cards, cnt + (h2_unseen if r != "2" else 0))
            if max_sz >= 6:
                return 5
            if max_sz == 5:
                best_tier = max(best_tier, 3)
            elif max_sz == 4:
                best_tier = max(best_tier, 2)

        # Check if any straight flush is still possible in unknown_pool
        if best_tier < 4 and max_enemy_cards >= 5:
            from .cards import SUITS
            from .rules import STRAIGHT_WINDOWS

            for _, win in STRAIGHT_WINDOWS:
                for suit in SUITS:
                    missing = sum(
                        1 for r in win if self.unknown_pool.get(f"{suit}{r}", 0) == 0
                    )
                    if missing <= h2_unseen:
                        return 4
        return best_tier

    def is_highest_remaining(self, card_type: str, comp_key: tuple[int, ...]) -> bool:
        """Rough check if a single or pair is the highest remaining non-bomb of its type."""
        unseen = self.unseen_rank_counts()
        power = comp_key[0]
        if card_type == "SINGLE":
            for r, cnt in unseen.items():
                if cnt > 0 and RANK_POWER[r] > power:
                    return False
            return True
        if card_type == "PAIR":
            h2 = self.unknown_pool.get(WILDCARD_CARD, 0)
            for r, cnt in unseen.items():
                if RANK_POWER[r] > power:
                    if r in ("BJ", "RJ"):
                        if cnt >= 2:
                            return False
                    else:
                        if cnt + (h2 if r != "2" else 0) >= 2:
                            return False
            return True
        return False


class TrackerRegistry:
    """Manages isolated GameState buckets across games and seats."""

    def __init__(self) -> None:
        self._states: dict[tuple[int, str, int, str], GameState] = {}

    def get_or_create(self, req: dict) -> GameState:
        r = int(req.get("round", 0))
        stage = str(req.get("stage", ""))
        game_no = int(req.get("game_no", 0))
        seat = str(req.get("seat", "S"))
        key = (r, stage, game_no, seat)

        # CHECK requests never persist or mutate game history
        if stage == "CHECK":
            return GameState(
                bucket_key=key,
                seat=seat,
                partner_seat=PARTNER_MAP[seat],
                next_seat=NEXT_SEAT_MAP[seat],
                prev_seat=PREV_SEAT_MAP[seat],
            )

        if key not in self._states:
            # Strict rule compliance: keep only the active game, never retain prior games
            self._states.clear()
            self._states[key] = GameState(
                bucket_key=key,
                seat=seat,
                partner_seat=PARTNER_MAP[seat],
                next_seat=NEXT_SEAT_MAP[seat],
                prev_seat=PREV_SEAT_MAP[seat],
            )
        return self._states[key]
