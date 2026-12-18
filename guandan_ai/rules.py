"""Exact referee engine, rule validation, and legal move generator (Chapter 4)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from .cards import (
    JOKERS,
    POWER_TO_RANK,
    RANK_POWER,
    RANK_SEQ_LOW,
    SUITS,
    SUIT_STRENGTH,
    WILDCARD_CARD,
    card_power,
    card_rank,
    card_suit,
    format_sequence_cards,
    format_straight_cards,
    is_valid_card_code,
    sort_hand,
)

# CardType enums matching Appendix C
SINGLE = "SINGLE"
PAIR = "PAIR"
TRIPLET = "TRIPLET"
TRIPLET_WITH_PAIR = "TRIPLET_WITH_PAIR"
STRAIGHT = "STRAIGHT"
TRIPLE_PAIR = "TRIPLE_PAIR"
STEEL_PLATE = "STEEL_PLATE"
BOMB = "BOMB"
STRAIGHT_FLUSH = "STRAIGHT_FLUSH"
FOUR_JOKERS = "FOUR_JOKERS"

NORMAL_TYPES = frozenset({
    SINGLE,
    PAIR,
    TRIPLET,
    TRIPLET_WITH_PAIR,
    STRAIGHT,
    TRIPLE_PAIR,
    STEEL_PLATE,
})

# Precomputed consecutive windows for sequences
# 10 straights: A2345 (high=5) .. 10JQKA (high=14)
STRAIGHT_WINDOWS: list[tuple[int, tuple[str, ...]]] = []
_SEQ_LIST = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
for _start in range(10):  # 0..9 -> A2345 .. 10JQKA
    _win = tuple(_SEQ_LIST[_start : _start + 5])
    _high_pos = _start + 5  # 5..14
    STRAIGHT_WINDOWS.append((_high_pos, _win))

# 12 triple pairs: AA2233 (high=3) .. QQKKAA (high=14)
TRIPLE_PAIR_WINDOWS: list[tuple[int, tuple[str, ...]]] = []
for _start in range(12):  # 0..11 -> A23 .. QKA
    _win = tuple(_SEQ_LIST[_start : _start + 3])
    _high_pos = _start + 3  # 3..14
    TRIPLE_PAIR_WINDOWS.append((_high_pos, _win))

# 13 steel plates: AAA222 (high=2) .. KKKAAA (high=14)
STEEL_PLATE_WINDOWS: list[tuple[int, tuple[str, ...]]] = []
for _start in range(13):  # 0..12 -> A2 .. KA
    _win = tuple(_SEQ_LIST[_start : _start + 2])
    _high_pos = _start + 2  # 2..14
    STEEL_PLATE_WINDOWS.append((_high_pos, _win))


class RuleViolation(Exception):
    """Raised when a play violates platform rules, carrying exact reason enum."""

    def __init__(self, reason: str, message: str = "") -> None:
        self.reason = reason
        super().__init__(message or reason)


@dataclass(frozen=True)
class EvaluatedPlay:
    """Validated play with tier, comparison key, and normalized payload."""

    card_type: str
    tier: int
    comp_key: tuple[int, ...]
    cards: tuple[str, ...]
    wildcard: tuple[tuple[str, str], ...]  # canonical (("H2", "SJ"), ...)

    def to_payload(self) -> dict:
        """Serialize to POST /act play response format."""
        payload: dict = {"action": "play", "cards": list(self.cards)}
        if self.wildcard:
            payload["wildcard"] = dict(self.wildcard)
        return payload


def _parse_wildcard_targets(
    cards: list[str], wildcard: dict[str, str] | None
) -> tuple[list[str], list[str]]:
    """Resolve H2 wildcard mapping and return (effective_cards, ordered_targets)."""
    if not wildcard:
        return list(cards), []

    if not isinstance(wildcard, dict):
        raise RuleViolation("WILDCARD_MISSING", "wildcard must be a dict")

    for k in wildcard:
        if k != WILDCARD_CARD:
            raise RuleViolation("WILDCARD_MISSING", f"unexpected wildcard key: {k}")

    raw_val = wildcard.get(WILDCARD_CARD, "")
    if not isinstance(raw_val, str) or not raw_val.strip():
        raise RuleViolation("WILDCARD_MISSING", "empty wildcard mapping")

    targets = [t.strip() for t in raw_val.split(",")]
    h2_count = sum(1 for c in cards if c == WILDCARD_CARD)
    if len(targets) != h2_count:
        raise RuleViolation(
            "WILDCARD_MISSING",
            f"H2 count ({h2_count}) != wildcard targets ({len(targets)})",
        )

    for t in targets:
        if not is_valid_card_code(t) or t in JOKERS:
            raise RuleViolation("WILDCARD_MISSING", f"invalid wildcard target: {t}")

    eff_cards: list[str] = []
    t_idx = 0
    for c in cards:
        if c == WILDCARD_CARD:
            eff_cards.append(targets[t_idx])
            t_idx += 1
        else:
            eff_cards.append(c)
    return eff_cards, targets


def _check_consecutive_ranks(rank_counts: Counter[str], group_size: int, num_groups: int) -> int | None:
    """Return high sequence position if rank_counts has exactly num_groups consecutive ranks of group_size."""
    if len(rank_counts) != num_groups:
        return None
    if any(cnt != group_size for cnt in rank_counts.values()):
        return None
    if any(r in JOKERS for r in rank_counts):
        return None

    ranks = set(rank_counts.keys())
    if num_groups == 5 and group_size == 1:
        windows = STRAIGHT_WINDOWS
    elif num_groups == 3 and group_size == 2:
        windows = TRIPLE_PAIR_WINDOWS
    elif num_groups == 2 and group_size == 3:
        windows = STEEL_PLATE_WINDOWS
    else:
        return None

    for high_pos, win in windows:
        if ranks == set(win):
            return high_pos
    return None


def _is_straight_ordered(eff_cards: list[str]) -> bool:
    """Verify cards are in ascending sequence order (rule 4.4.2)."""
    ranks = {card_rank(c) for c in eff_cards}
    a_as_high = "K" in ranks

    def seq_pos(c: str) -> int:
        r = card_rank(c)
        return 14 if (r == "A" and a_as_high) else RANK_SEQ_LOW[r]

    positions = [seq_pos(c) for c in eff_cards]
    return positions == sorted(positions)


def evaluate_play(
    cards: list[str],
    wildcard: dict[str, str] | None = None,
    hand: Iterable[str] | None = None,
    enforce_straight_order: bool = True,
) -> EvaluatedPlay:
    """Validate and classify a play according to Chapter 4 rules."""
    if not isinstance(cards, list) or not cards:
        raise RuleViolation("INVALID_COMBINATION", "cards must be a non-empty list")

    for c in cards:
        if not is_valid_card_code(c):
            raise RuleViolation("CARD_NOT_IN_HAND", f"invalid card code: {c}")

    if hand is not None:
        hand_counts = Counter(hand)
        play_counts = Counter(cards)
        for c, cnt in play_counts.items():
            if hand_counts[c] < cnt:
                raise RuleViolation("CARD_NOT_IN_HAND", f"card {c} exceeds hand count")

    eff_cards, targets = _parse_wildcard_targets(cards, wildcard)
    n = len(eff_cards)
    rank_counts = Counter(card_rank(c) for c in eff_cards)
    wc_tuple = ((WILDCARD_CARD, ",".join(targets)),) if targets else ()

    # 1. SINGLE
    if n == 1:
        r = card_rank(eff_cards[0])
        return EvaluatedPlay(SINGLE, 1, (RANK_POWER[r],), tuple(cards), wc_tuple)

    # 2. PAIR
    if n == 2:
        if len(rank_counts) == 1:
            r = next(iter(rank_counts))
            return EvaluatedPlay(PAIR, 1, (RANK_POWER[r],), tuple(cards), wc_tuple)
        raise RuleViolation("INVALID_COMBINATION", "2 cards must have same rank")

    # 3. TRIPLET
    if n == 3:
        if len(rank_counts) == 1:
            r = next(iter(rank_counts))
            if r in JOKERS:
                raise RuleViolation("INVALID_COMBINATION", "jokers cannot form triplet")
            return EvaluatedPlay(TRIPLET, 1, (RANK_POWER[r],), tuple(cards), wc_tuple)
        raise RuleViolation("INVALID_COMBINATION", "3 cards must have same rank")

    # 4. FOUR_JOKERS or 4-card BOMB
    if n == 4:
        if rank_counts.get("BJ", 0) == 2 and rank_counts.get("RJ", 0) == 2:
            return EvaluatedPlay(FOUR_JOKERS, 6, (), tuple(cards), wc_tuple)
        if len(rank_counts) == 1:
            r = next(iter(rank_counts))
            if r not in JOKERS:
                return EvaluatedPlay(BOMB, 2, (RANK_POWER[r],), tuple(cards), wc_tuple)
        raise RuleViolation("INVALID_COMBINATION", "invalid 4-card combination")

    # 5. BOMB (5 cards) / TRIPLET_WITH_PAIR / STRAIGHT_FLUSH / STRAIGHT
    if n == 5:
        if len(rank_counts) == 1:
            r = next(iter(rank_counts))
            if r not in JOKERS:
                return EvaluatedPlay(BOMB, 3, (RANK_POWER[r],), tuple(cards), wc_tuple)

        if len(rank_counts) == 2:
            counts_sorted = sorted(rank_counts.items(), key=lambda x: x[1], reverse=True)
            if counts_sorted[0][1] == 3 and counts_sorted[1][1] == 2:
                triplet_rank = counts_sorted[0][0]
                if triplet_rank not in JOKERS:
                    return EvaluatedPlay(
                        TRIPLET_WITH_PAIR, 1, (RANK_POWER[triplet_rank],), tuple(cards), wc_tuple
                    )

        high_pos = _check_consecutive_ranks(rank_counts, group_size=1, num_groups=5)
        if high_pos is not None:
            if enforce_straight_order and not _is_straight_ordered(eff_cards):
                raise RuleViolation(
                    "INVALID_COMBINATION", "straight cards must be in ascending order"
                )
            suits = {card_suit(c) for c in eff_cards}
            if len(suits) == 1 and None not in suits:
                return EvaluatedPlay(
                    STRAIGHT_FLUSH,
                    4,
                    (high_pos,),
                    tuple(cards),
                    wc_tuple,
                )
            return EvaluatedPlay(STRAIGHT, 1, (high_pos,), tuple(cards), wc_tuple)

        raise RuleViolation("INVALID_COMBINATION", "invalid 5-card combination")

    # 6. BOMB (6 cards) / TRIPLE_PAIR / STEEL_PLATE
    if n == 6:
        if len(rank_counts) == 1:
            r = next(iter(rank_counts))
            if r not in JOKERS:
                return EvaluatedPlay(BOMB, 5, (6, RANK_POWER[r]), tuple(cards), wc_tuple)

        tp_high = _check_consecutive_ranks(rank_counts, group_size=2, num_groups=3)
        if tp_high is not None:
            return EvaluatedPlay(TRIPLE_PAIR, 1, (tp_high,), tuple(cards), wc_tuple)

        sp_high = _check_consecutive_ranks(rank_counts, group_size=3, num_groups=2)
        if sp_high is not None:
            return EvaluatedPlay(STEEL_PLATE, 1, (sp_high,), tuple(cards), wc_tuple)

        raise RuleViolation("INVALID_COMBINATION", "invalid 6-card combination")

    # 7..10: BOMB (7..10 cards)
    if 7 <= n <= 10:
        if len(rank_counts) == 1:
            r = next(iter(rank_counts))
            if r not in JOKERS:
                return EvaluatedPlay(BOMB, 5, (n, RANK_POWER[r]), tuple(cards), wc_tuple)

    raise RuleViolation("INVALID_COMBINATION", f"invalid {n}-card combination")


def can_beat(candidate: EvaluatedPlay, target: EvaluatedPlay | None) -> bool:
    """Return True if candidate legally beats target (or target is None when leading)."""
    if target is None:
        return True
    if candidate.tier != target.tier:
        return candidate.tier > target.tier
    if candidate.tier == 1:
        if candidate.card_type != target.card_type:
            return False
    return candidate.comp_key > target.comp_key


def _pick_non_wildcard_cards_by_rank(hand: list[str]) -> dict[str, list[str]]:
    """Group non-H2 cards by rank, preserving platform sort order (S > H > D > C)."""
    by_rank: dict[str, list[str]] = {}
    for c in sort_hand(hand):
        if c == WILDCARD_CARD:
            continue
        by_rank.setdefault(card_rank(c), []).append(c)
    return by_rank


def _choose_rank_cards(cards_of_rank: list[str], count: int) -> list[str]:
    """Choose `count` cards from a rank, preferring suits less likely needed for straight flush (C/D first)."""
    # sort_hand has S,H,D,C; take from the end (C, D first) to preserve S/H for SF if tied
    if count >= len(cards_of_rank):
        return list(cards_of_rank[:count])
    return list(cards_of_rank[-count:])


def generate_legal_moves(
    hand: list[str],
    target: EvaluatedPlay | None = None,
    include_wildcard_combos: bool = True,
) -> list[EvaluatedPlay]:
    """Generate all strategically distinct legal plays from `hand` that beat `target`.

    Deduplicates equivalent suit choices for non-flush combos to keep branching factor fast,
    while preserving suit diversity for straights/straight flushes and keeping optimal card choice.
    """
    hand_sorted = sort_hand(hand)
    h2_count = sum(1 for c in hand_sorted if c == WILDCARD_CARD)
    by_rank = _pick_non_wildcard_cards_by_rank(hand_sorted)

    # Also track total natural cards per rank including H2 for natural-2 plays
    all_by_rank: dict[str, list[str]] = {}
    for c in hand_sorted:
        all_by_rank.setdefault(card_rank(c), []).append(c)

    moves: list[EvaluatedPlay] = []
    seen_keys: set[tuple] = set()

    def add_move(play: EvaluatedPlay, extra_dedup: object = None) -> None:
        if not can_beat(play, target):
            return
        dedup_key = (play.card_type, play.tier, play.comp_key, play.wildcard, extra_dedup)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            moves.append(play)

    want_tier = target.tier if target is not None else 0
    want_type = target.card_type if (target is not None and target.tier == 1) else None

    # --- Tier 6: FOUR_JOKERS ---
    if len(all_by_rank.get("BJ", [])) == 2 and len(all_by_rank.get("RJ", [])) == 2:
        add_move(EvaluatedPlay(FOUR_JOKERS, 6, (), ("BJ", "BJ", "RJ", "RJ"), ()))

    # --- Tier 2, 3, 5: BOMBS (4..10 cards) ---
    # Natural bombs (including natural 2s)
    for r, r_cards in all_by_rank.items():
        if r in JOKERS:
            continue
        max_nat = len(r_cards)
        for sz in range(4, max_nat + 1):
            chosen = tuple(_choose_rank_cards(r_cards, sz))
            tier = 2 if sz == 4 else (3 if sz == 5 else 5)
            key = (RANK_POWER[r],) if sz <= 5 else (sz, RANK_POWER[r])
            add_move(EvaluatedPlay(BOMB, tier, key, chosen, ()))

    # Wildcard bombs (using 1 or 2 H2 on non-2 ranks)
    if include_wildcard_combos and h2_count > 0:
        for r, r_cards in by_rank.items():
            if r in JOKERS or r == "2":
                continue
            nat = len(r_cards)
            for use_w in range(1, h2_count + 1):
                sz = nat + use_w
                if sz < 4:
                    continue
                # Also allow partial nat + use_w if nat is large? No, using all nat is strictly stronger or equal
                # Wait: if we have 5 nat + 1 H2 -> 6 bomb (tier 5) vs 4 nat + 1 H2 -> 5 bomb (rarely better to waste H2).
                # Generate full nat + use_w bomb:
                chosen = tuple(r_cards) + (WILDCARD_CARD,) * use_w
                # Pick a dummy valid target card of rank r
                target_str = ",".join([f"S{r}"] * use_w)
                tier = 2 if sz == 4 else (3 if sz == 5 else 5)
                key = (RANK_POWER[r],) if sz <= 5 else (sz, RANK_POWER[r])
                add_move(EvaluatedPlay(BOMB, tier, key, chosen, ((WILDCARD_CARD, target_str),)))

    # --- Tier 4 & Tier 1: STRAIGHT_FLUSH and STRAIGHT ---
    if want_type in (None, STRAIGHT) or want_tier <= 4:
        # 1) Natural straights & straight flushes (using H2 naturally only as '2')
        # Also wildcard straights & straight flushes (using H2 as any rank in window)
        by_rank_suit: dict[tuple[str, str], str] = {}
        for c in hand_sorted:
            if c != WILDCARD_CARD and c not in JOKERS:
                by_rank_suit[(card_rank(c), card_suit(c) or "")] = c

        # Straight Flushes first (check all 10 windows x 4 suits)
        for high_pos, win in STRAIGHT_WINDOWS:
            for suit in SUITS:
                present: list[str] = []
                missing_cards: list[str] = []
                for r in win:
                    target_card = f"{suit}{r}"
                    if target_card == WILDCARD_CARD:
                        # H2 is literally Heart 2
                        if h2_count > 0:
                            present.append(WILDCARD_CARD)
                        else:
                            missing_cards.append(target_card)
                    elif (r, suit) in by_rank_suit:
                        present.append(target_card)
                    else:
                        missing_cards.append(target_card)

                # Available H2s not already used as natural H2 in this SF
                used_nat_h2 = 1 if (WILDCARD_CARD in present) else 0
                avail_h2 = h2_count - used_nat_h2
                if len(missing_cards) == 0:
                    ordered_list, _ = format_straight_cards(present)
                    ordered = tuple(ordered_list)
                    add_move(
                        EvaluatedPlay(
                            STRAIGHT_FLUSH, 4, (high_pos,), ordered, ()
                        ),
                        extra_dedup=suit,
                    )
                elif include_wildcard_combos and 0 < len(missing_cards) <= avail_h2:
                    raw = present + [WILDCARD_CARD] * len(missing_cards)
                    if used_nat_h2 == 1:
                        all_targets = ["H2"] + missing_cards
                        ordered_list, ordered_targets = format_straight_cards(raw, all_targets)
                    else:
                        ordered_list, ordered_targets = format_straight_cards(raw, missing_cards)
                    ordered = tuple(ordered_list)
                    wc = ((WILDCARD_CARD, ",".join(ordered_targets)),)
                    add_move(
                        EvaluatedPlay(
                            STRAIGHT_FLUSH, 4, (high_pos,), ordered, wc
                        ),
                        extra_dedup=suit,
                    )

        # Normal Straights (only needed if target is None or STRAIGHT)
        if want_type in (None, STRAIGHT):
            for high_pos, win in STRAIGHT_WINDOWS:
                present_nat: list[str] = []
                missing_ranks: list[str] = []
                for r in win:
                    if r in all_by_rank:
                        present_nat.append(_choose_rank_cards(all_by_rank[r], 1)[0])
                    else:
                        missing_ranks.append(r)

                if len(missing_ranks) == 0:
                    # Check it didn't accidentally form a straight flush
                    suits = {card_suit(c) for c in present_nat}
                    if len(suits) > 1:
                        ordered_list, _ = format_straight_cards(present_nat)
                        add_move(EvaluatedPlay(STRAIGHT, 1, (high_pos,), tuple(ordered_list), ()))
                    else:
                        # Try swapping one card's suit to make a non-flush straight if available
                        swapped = False
                        for idx, r in enumerate(win):
                            for alt in all_by_rank[r]:
                                if card_suit(alt) != card_suit(present_nat[idx]):
                                    alt_list = list(present_nat)
                                    alt_list[idx] = alt
                                    ordered_list, _ = format_straight_cards(alt_list)
                                    add_move(EvaluatedPlay(STRAIGHT, 1, (high_pos,), tuple(ordered_list), ()))
                                    swapped = True
                                    break
                            if swapped:
                                break
                elif include_wildcard_combos:
                    # Use unused H2s to fill missing_ranks (can't double-use H2 if '2' was taken from H2)
                    used_h2 = sum(1 for c in present_nat if c == WILDCARD_CARD)
                    avail_h2 = h2_count - used_h2
                    if 0 < len(missing_ranks) <= avail_h2:
                        # Choose target suits that avoid accidentally forming a Straight Flush (unless SF already generated)
                        present_suits = {card_suit(c) for c in present_nat}
                        targets: list[str] = []
                        for mr in missing_ranks:
                            chosen_suit = "C" if "C" not in present_suits else ("D" if "D" not in present_suits else "S")
                            if len(present_suits) == 1 and chosen_suit in present_suits:
                                chosen_suit = "D" if chosen_suit != "D" else "C"
                            targets.append(f"{chosen_suit}{mr}")
                            present_suits.add(chosen_suit)
                        raw = present_nat + [WILDCARD_CARD] * len(missing_ranks)
                        if used_h2 == 1:
                            other_twos = [c for c in all_by_rank.get("2", []) if c != WILDCARD_CARD]
                            if other_twos:
                                idx_h2 = raw.index(WILDCARD_CARD)
                                raw[idx_h2] = other_twos[0]
                                ordered_list, ordered_targets = format_straight_cards(raw, targets)
                            else:
                                # Reorder natural H2 + wildcard targets cleanly
                                ordered_list, ordered_targets = format_straight_cards(raw, ["H2"] + targets)
                        else:
                            ordered_list, ordered_targets = format_straight_cards(raw, targets)
                        ordered = tuple(ordered_list)
                        wc = ((WILDCARD_CARD, ",".join(ordered_targets)),)
                        # Check it's not a straight flush (SF already handled above)
                        eff_list = [c for c in ordered if c != WILDCARD_CARD] + ordered_targets
                        if len({card_suit(t) for t in eff_list}) > 1:
                            add_move(EvaluatedPlay(STRAIGHT, 1, (high_pos,), ordered, wc))

    if want_tier >= 2:
        # Target is already bomb/SF/four jokers; no Tier 1 moves can beat it
        return moves

    # --- Tier 1: SINGLE ---
    if want_type in (None, SINGLE):
        for r, r_cards in all_by_rank.items():
            # Take lowest suit priority (or H2 if only H2)
            c = r_cards[-1]
            add_move(EvaluatedPlay(SINGLE, 1, (RANK_POWER[r],), (c,), ()))

    # --- Tier 1: PAIR ---
    if want_type in (None, PAIR):
        for r, r_cards in all_by_rank.items():
            if len(r_cards) >= 2:
                chosen = tuple(_choose_rank_cards(r_cards, 2))
                add_move(EvaluatedPlay(PAIR, 1, (RANK_POWER[r],), chosen, ()))
        if include_wildcard_combos and h2_count > 0:
            for r, r_cards in by_rank.items():
                if r in JOKERS or r == "2":
                    continue
                if len(r_cards) >= 1:
                    chosen = (_choose_rank_cards(r_cards, 1)[0], WILDCARD_CARD)
                    add_move(
                        EvaluatedPlay(
                            PAIR, 1, (RANK_POWER[r],), chosen, ((WILDCARD_CARD, f"C{r}"),)
                        )
                    )

    # --- Tier 1: TRIPLET ---
    if want_type in (None, TRIPLET):
        for r, r_cards in all_by_rank.items():
            if r in JOKERS:
                continue
            if len(r_cards) >= 3:
                chosen = tuple(_choose_rank_cards(r_cards, 3))
                add_move(EvaluatedPlay(TRIPLET, 1, (RANK_POWER[r],), chosen, ()))
        if include_wildcard_combos and h2_count > 0:
            for r, r_cards in by_rank.items():
                if r in JOKERS or r == "2":
                    continue
                for use_w in range(1, h2_count + 1):
                    need_nat = 3 - use_w
                    if need_nat >= 1 and len(r_cards) >= need_nat:
                        chosen = tuple(_choose_rank_cards(r_cards, need_nat)) + (WILDCARD_CARD,) * use_w
                        target_str = ",".join([f"C{r}"] * use_w)
                        add_move(
                            EvaluatedPlay(
                                TRIPLET,
                                1,
                                (RANK_POWER[r],),
                                chosen,
                                ((WILDCARD_CARD, target_str),),
                            )
                        )

    # --- Tier 1: TRIPLET_WITH_PAIR ---
    if want_type in (None, TRIPLET_WITH_PAIR):
        # Generate triplets & pairs (avoid double-counting H2!)
        triplets_cand: list[tuple[str, tuple[str, ...], int, list[str]]] = []
        pairs_cand: list[tuple[str, tuple[str, ...], int, list[str]]] = []

        for r, r_cards in all_by_rank.items():
            if r not in JOKERS and len(r_cards) >= 3:
                ch = tuple(_choose_rank_cards(r_cards, 3))
                used_h2 = sum(1 for c in ch if c == WILDCARD_CARD)
                triplets_cand.append((r, ch, used_h2, []))
            if len(r_cards) >= 2:
                ch = tuple(_choose_rank_cards(r_cards, 2))
                used_h2 = sum(1 for c in ch if c == WILDCARD_CARD)
                pairs_cand.append((r, ch, used_h2, []))

        if include_wildcard_combos and h2_count > 0:
            for r, r_cards in by_rank.items():
                if r in JOKERS or r == "2":
                    continue
                for use_w in range(1, h2_count + 1):
                    need_nat = 3 - use_w
                    if need_nat >= 1 and len(r_cards) >= need_nat:
                        ch = tuple(_choose_rank_cards(r_cards, need_nat)) + (WILDCARD_CARD,) * use_w
                        triplets_cand.append((r, ch, use_w, [f"C{r}"] * use_w))
                if len(r_cards) >= 1:
                    ch = (_choose_rank_cards(r_cards, 1)[0], WILDCARD_CARD)
                    pairs_cand.append((r, ch, 1, [f"C{r}"]))

        # Sort wing pairs: natural exact pairs (smallest first) before broken/high/wildcard pairs
        pairs_cand.sort(
            key=lambda p: (
                bool(p[3]),  # non-wildcard first
                len(all_by_rank.get(p[0], [])) != 2,  # exact 2-card pairs before breaking triplets/bombs
                RANK_POWER[p[0]],  # smallest rank first (33, 44, 66 before AA, 22, RJ)
            )
        )
        max_wings = 4 if len(hand_sorted) > 10 else 8

        for tr_r, tr_cards, tr_h2, tr_targets in triplets_cand:
            added_for_tr = 0
            for pr_r, pr_cards, pr_h2, pr_targets in pairs_cand:
                if tr_r == pr_r:
                    continue
                if tr_h2 + pr_h2 > h2_count:
                    continue
                # If wildcard is declared, every H2 in cards must appear in wildcard targets in exact order
                if tr_targets or pr_targets:
                    tr_t_list = tr_targets if tr_targets else (["H2"] * tr_h2)
                    pr_t_list = pr_targets if pr_targets else (["H2"] * pr_h2)
                    all_targets = tr_t_list + pr_t_list
                else:
                    all_targets = []
                wc = ((WILDCARD_CARD, ",".join(all_targets)),) if all_targets else ()
                add_move(
                    EvaluatedPlay(
                        TRIPLET_WITH_PAIR, 1, (RANK_POWER[tr_r],), tr_cards + pr_cards, wc
                    ),
                    extra_dedup=pr_r,
                )
                added_for_tr += 1
                if added_for_tr >= max_wings:
                    break

    # --- Tier 1: TRIPLE_PAIR ---
    if want_type in (None, TRIPLE_PAIR):
        for high_pos, win in TRIPLE_PAIR_WINDOWS:
            _gen_group_sequence(
                win,
                group_size=2,
                card_type=TRIPLE_PAIR,
                high_pos=high_pos,
                by_rank=by_rank,
                all_by_rank=all_by_rank,
                h2_count=h2_count,
                include_wildcard_combos=include_wildcard_combos,
                add_move=add_move,
            )

    # --- Tier 1: STEEL_PLATE ---
    if want_type in (None, STEEL_PLATE):
        for high_pos, win in STEEL_PLATE_WINDOWS:
            _gen_group_sequence(
                win,
                group_size=3,
                card_type=STEEL_PLATE,
                high_pos=high_pos,
                by_rank=by_rank,
                all_by_rank=all_by_rank,
                h2_count=h2_count,
                include_wildcard_combos=include_wildcard_combos,
                add_move=add_move,
            )

    return moves


def _gen_group_sequence(
    win: tuple[str, ...],
    group_size: int,
    card_type: str,
    high_pos: int,
    by_rank: dict[str, list[str]],
    all_by_rank: dict[str, list[str]],
    h2_count: int,
    include_wildcard_combos: bool,
    add_move,
) -> None:
    """Helper to generate TRIPLE_PAIR (group_size=2) or STEEL_PLATE (group_size=3)."""
    # First try pure natural (using H2 only as natural '2' if needed)
    nat_cards: list[str] = []
    used_h2_as_2 = 0
    possible_nat = True
    for r in win:
        avail = all_by_rank.get(r, [])
        if len(avail) >= group_size:
            ch = _choose_rank_cards(avail, group_size)
            nat_cards.extend(ch)
            if r == "2":
                used_h2_as_2 += sum(1 for c in ch if c == WILDCARD_CARD)
        else:
            possible_nat = False
            break
    if possible_nat:
        add_move(EvaluatedPlay(card_type, 1, (high_pos,), tuple(nat_cards), ()))

    if not include_wildcard_combos or h2_count == 0:
        return

    # Now try using H2 as wildcard for missing slots in win
    # For rank "2", use all_by_rank["2"] minus any wildcard H2s reserved; simpler: separate non-H2 vs H2
    # Wait: if "2" is in win, H2 IS a "2", so only non-2 ranks in win need H2 substitution
    non_h2_cards: list[str] = []
    targets: list[str] = []
    needed_h2 = 0
    for r in win:
        avail = by_rank.get(r, [])
        take = min(len(avail), group_size)
        non_h2_cards.extend(_choose_rank_cards(avail, take))
        deficit = group_size - take
        if deficit > 0:
            if r == "2":
                # H2 acts naturally as 2 here! Let's fill with natural H2 first
                needed_h2 += deficit
                # If we use H2 as wildcard elsewhere too, we shouldn't mix implicit/explicit H2 ambiguously;
                # explicitly declare "H2" -> "H2" for any natural H2 if there are other wildcard targets.
                targets.extend(["H2"] * deficit)
            else:
                needed_h2 += deficit
                targets.extend([f"C{r}"] * deficit)

    if 0 < needed_h2 <= h2_count:
        # Check if all targets are just "H2" (meaning H2 only acted naturally as 2) -> already covered by possible_nat
        if any(t != "H2" for t in targets):
            raw = non_h2_cards + [WILDCARD_CARD] * needed_h2
            ordered_cards, ordered_targets = format_sequence_cards(raw, targets)
            wc = ((WILDCARD_CARD, ",".join(ordered_targets)),)
            add_move(EvaluatedPlay(card_type, 1, (high_pos,), tuple(ordered_cards), wc))
