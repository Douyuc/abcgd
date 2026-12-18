"""Card definitions, encoding/decoding, rank strength, and sequence positions."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

SUITS = ("S", "H", "D", "C")
SUIT_STRENGTH = {"S": 4, "H": 3, "D": 2, "C": 1}

RANKS = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2")
# Single-card power order: 3 < 4 < ... < K < A < 2 < BJ < RJ
RANK_POWER = {
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "2": 15,  # Level card is fixed to "2"
    "BJ": 16,
    "RJ": 17,
}
POWER_TO_RANK = {v: k for k, v in RANK_POWER.items()}

# Sequence positions: A(1), 2(2), 3(3), ..., K(13), A(14). Jokers cannot join sequences.
SEQ_RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
RANK_SEQ_LOW = {
    "A": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
}

WILDCARD_CARD = "H2"
JOKERS = ("BJ", "RJ")

# Full 108-card deck (2 standard 54-card decks)
SINGLE_DECK_CARDS = tuple(f"{s}{r}" for s in SUITS for r in RANKS) + JOKERS
FULL_DECK_CARDS = SINGLE_DECK_CARDS * 2
FULL_DECK_COUNTS: Counter[str] = Counter(FULL_DECK_CARDS)
ALL_VALID_CARDS = frozenset(SINGLE_DECK_CARDS)

# Counter-clockwise table order and partnerships
SEATS = ("S", "E", "N", "W")
PARTNER_MAP = {"S": "N", "N": "S", "E": "W", "W": "E"}
NEXT_SEAT_MAP = {"S": "E", "E": "N", "N": "W", "W": "S"}
PREV_SEAT_MAP = {"S": "W", "W": "N", "N": "E", "E": "S"}


def is_valid_card_code(card: str) -> bool:
    """Return True if card string is a valid encoded card."""
    return isinstance(card, str) and card in ALL_VALID_CARDS


def card_suit(card: str) -> str | None:
    """Return suit letter ('S','H','D','C') or None for jokers."""
    if card in JOKERS:
        return None
    return card[0]


def card_rank(card: str) -> str:
    """Return rank string ('3'..'2','BJ','RJ')."""
    if card in JOKERS:
        return card
    return card[1:]


def card_power(card: str) -> int:
    """Return single-card strength integer (3..17)."""
    return RANK_POWER[card_rank(card)]


def card_sort_key(card: str) -> tuple[int, int]:
    """Match platform sort order: descending power, then S > H > D > C."""
    suit = card_suit(card)
    suit_val = SUIT_STRENGTH.get(suit, 5)
    return (-card_power(card), -suit_val)


def sort_hand(cards: Iterable[str]) -> list[str]:
    """Sort cards in platform order (descending power, S > H > D > C)."""
    return sorted(cards, key=card_sort_key)


def sort_cards_asc(cards: Iterable[str]) -> list[str]:
    """Sort cards ascending by power, then C < D < H < S."""
    return sorted(cards, key=lambda c: (card_power(c), SUIT_STRENGTH.get(card_suit(c), 5)))


def format_sequence_cards(
    cards: list[str], wildcard_targets: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Order sequence cards (STRAIGHT, STRAIGHT_FLUSH, TRIPLE_PAIR, STEEL_PLATE) ascending.

    When H2 acts as a wildcard target, it is placed in the target's sequence position.
    Returns (ordered_cards, ordered_wildcard_targets) matching H2 appearances in ordered_cards.
    """
    targets = list(wildcard_targets or [])
    t_idx = 0
    effective_pairs: list[tuple[str, str]] = []
    for c in cards:
        if c == WILDCARD_CARD and t_idx < len(targets):
            effective_pairs.append((c, targets[t_idx]))
            t_idx += 1
        else:
            effective_pairs.append((c, c))

    ranks = {card_rank(eff) for _, eff in effective_pairs}
    # A acts as 14 iff paired with K (covers 10JQKA, QQKKAA, KKKAAA); otherwise 1 (A2345, AA2233, AAA222)
    a_as_high = "K" in ranks

    def seq_pos(eff_card: str) -> tuple[int, int]:
        r = card_rank(eff_card)
        pos = 14 if (r == "A" and a_as_high) else RANK_SEQ_LOW[r]
        suit_val = SUIT_STRENGTH.get(card_suit(eff_card) or "", 0)
        return (pos, suit_val)

    effective_pairs.sort(key=lambda pair: seq_pos(pair[1]))
    ordered_cards = [orig for orig, _ in effective_pairs]
    ordered_targets = [eff for orig, eff in effective_pairs if orig == WILDCARD_CARD and targets]
    return ordered_cards, ordered_targets


def format_straight_cards(
    cards: list[str], wildcard_targets: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Backward-compatible alias for format_sequence_cards."""
    return format_sequence_cards(cards, wildcard_targets)
