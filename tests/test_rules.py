"""Unit tests verifying exact compliance with Chapter 4 and Appendices A & B."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.rules import (
    BOMB,
    FOUR_JOKERS,
    PAIR,
    SINGLE,
    STEEL_PLATE,
    STRAIGHT,
    STRAIGHT_FLUSH,
    TRIPLE_PAIR,
    TRIPLET,
    TRIPLET_WITH_PAIR,
    RuleViolation,
    can_beat,
    evaluate_play,
    generate_legal_moves,
)


class TestRulesCompliance(unittest.TestCase):
    def test_appendix_b_legal_cases(self) -> None:
        self.assertEqual(evaluate_play(["S9", "C9"]).card_type, PAIR)
        self.assertEqual(evaluate_play(["S9", "H9", "D9"]).card_type, TRIPLET)
        self.assertEqual(
            evaluate_play(["S9", "H9", "D9", "S6", "C6"]).card_type, TRIPLET_WITH_PAIR
        )
        self.assertEqual(
            evaluate_play(["S7", "H8", "D9", "C10", "SJ"]).card_type, STRAIGHT
        )
        self.assertEqual(
            evaluate_play(["S7", "S8", "S9", "S10", "SJ"]).card_type, STRAIGHT_FLUSH
        )
        self.assertEqual(evaluate_play(["SA", "H2", "D3", "S4", "C5"]).card_type, STRAIGHT)
        self.assertEqual(evaluate_play(["S2", "H3", "D4", "S5", "C6"]).card_type, STRAIGHT)
        self.assertEqual(
            evaluate_play(["S3", "C3", "S4", "C4", "S5", "C5"]).card_type, TRIPLE_PAIR
        )
        self.assertEqual(
            evaluate_play(["SA", "HA", "S2", "H2", "S3", "H3"]).card_type, TRIPLE_PAIR
        )
        self.assertEqual(
            evaluate_play(["S3", "C3", "D3", "S4", "C4", "D4"]).card_type, STEEL_PLATE
        )
        self.assertEqual(
            evaluate_play(["SA", "HA", "DA", "S2", "H2", "D2"]).card_type, STEEL_PLATE
        )
        b4 = evaluate_play(["SA", "DA", "CA", "HA"])
        self.assertEqual((b4.card_type, b4.tier), (BOMB, 2))
        b5 = evaluate_play(["SA", "DA", "CA", "HA", "H2"], {"H2": "SA"})
        self.assertEqual((b5.card_type, b5.tier), (BOMB, 3))
        fj = evaluate_play(["BJ", "BJ", "RJ", "RJ"])
        self.assertEqual((fj.card_type, fj.tier), (FOUR_JOKERS, 6))

    def test_appendix_b_illegal_cases(self) -> None:
        illegal_combos = [
            ["SA", "S2"],
            ["SJ", "SQ", "SK", "SA", "S2"],
            ["SK", "SA", "S2", "S3", "S4"],
            ["S3", "S4", "S5", "S6"],
            ["S3", "S4", "S5", "S6", "S7", "S8"],
            ["SK", "CK", "SA", "CA", "S2", "C2"],
            ["S3", "C3", "D3", "S4", "C4", "D4", "S5", "C5", "D5"],
        ]
        for cards in illegal_combos:
            with self.subTest(cards=cards):
                with self.assertRaises(RuleViolation) as ctx:
                    evaluate_play(cards)
                self.assertEqual(ctx.exception.reason, "INVALID_COMBINATION")

        # Exceeding 2 copies in a hand -> CARD_NOT_IN_HAND
        with self.assertRaises(RuleViolation) as ctx:
            evaluate_play(["S6", "S6", "S6"], hand=["S6", "S6", "C6"])
        self.assertEqual(ctx.exception.reason, "CARD_NOT_IN_HAND")

        with self.assertRaises(RuleViolation) as ctx:
            evaluate_play(["ZZ9"])
        self.assertEqual(ctx.exception.reason, "CARD_NOT_IN_HAND")

    def test_six_tier_hierarchy_and_tiebreakers(self) -> None:
        four_jokers = evaluate_play(["BJ", "BJ", "RJ", "RJ"])
        bomb6_3 = evaluate_play(["S3", "S3", "H3", "H3", "D3", "C3"])
        sf_spade = evaluate_play(["S7", "S8", "S9", "S10", "SJ"])
        sf_heart = evaluate_play(["H7", "H8", "H9", "H10", "HJ"])
        sf_higher = evaluate_play(["H8", "H9", "H10", "HJ", "HQ"])
        bomb5_a = evaluate_play(["SA", "SA", "HA", "DA", "CA"])
        bomb4_2 = evaluate_play(["S2", "H2", "D2", "C2"])
        bomb4_a = evaluate_play(["SA", "HA", "DA", "CA"])

        self.assertTrue(can_beat(four_jokers, bomb6_3))
        self.assertTrue(can_beat(bomb6_3, sf_spade))
        # Page 20 §4.5.2: Straight Flush compares rank only, never suit
        self.assertFalse(can_beat(sf_spade, sf_heart))
        self.assertFalse(can_beat(sf_heart, sf_spade))
        self.assertTrue(can_beat(sf_higher, sf_spade))
        self.assertTrue(can_beat(sf_heart, bomb5_a))
        self.assertTrue(can_beat(bomb5_a, bomb4_2))
        self.assertTrue(can_beat(bomb4_2, bomb4_a))
        self.assertFalse(can_beat(bomb4_a, bomb4_2))

    def test_wildcard_rules_and_straight_order(self) -> None:
        # Page 18: H4 H5 H6 H7 H2 with H2 -> H8 is STRAIGHT_FLUSH
        ok = evaluate_play(["H4", "H5", "H6", "H7", "H2"], {"H2": "H8"})
        self.assertEqual(ok.card_type, STRAIGHT_FLUSH)
        self.assertEqual(ok.tier, 4)

        # Wrong position for H2 in straight must fail
        with self.assertRaises(RuleViolation) as ctx:
            evaluate_play(["H2", "H4", "H5", "H6", "H7"], {"H2": "H8"})
        self.assertEqual(ctx.exception.reason, "INVALID_COMBINATION")

        # Two wildcards in order forming 8-9-10-J-Q straight flush
        two_wc = evaluate_play(["S8", "S9", "S10", "H2", "H2"], {"H2": "SJ,SQ"})
        self.assertEqual(two_wc.card_type, STRAIGHT_FLUSH)

        # Wildcard declared as joker -> WILDCARD_MISSING
        with self.assertRaises(RuleViolation) as ctx:
            evaluate_play(["BJ", "H2"], {"H2": "BJ"})
        self.assertEqual(ctx.exception.reason, "WILDCARD_MISSING")

    def test_two_h2_one_natural_one_wildcard(self) -> None:
        """Page 22 §4.6.2: When 2 H2s are played & one acts naturally as 2, both must be declared."""
        sf = evaluate_play(["HA", "H2", "H3", "H4", "H2"], {"H2": "H2,H5"})
        self.assertEqual(sf.card_type, STRAIGHT_FLUSH)
        self.assertEqual(sf.tier, 4)

        with self.assertRaises(RuleViolation) as ctx:
            evaluate_play(["HA", "H2", "H3", "H4", "H2"], {"H2": "H5"})
        self.assertEqual(ctx.exception.reason, "WILDCARD_MISSING")

        tp = evaluate_play(["C9", "D9", "H2", "S2", "H2"], {"H2": "H9,H2"})
        self.assertEqual(tp.card_type, TRIPLET_WITH_PAIR)

        hand = ["HA", "H2", "H2", "H3", "H4", "C9", "D9", "S2"]
        moves = generate_legal_moves(hand, target=None, include_wildcard_combos=True)
        for m in moves:
            if sum(1 for c in m.cards if c == "H2") == 2 and m.wildcard:
                targets = m.wildcard[0][1].split(",")
                self.assertEqual(len(targets), 2)
            evaluate_play(
                list(m.cards),
                dict(m.wildcard) if m.wildcard else None,
                hand=hand,
                enforce_straight_order=True,
            )

    def test_generate_legal_moves_produces_only_valid_sorted_plays(self) -> None:
        hand = [
            "RJ", "H2", "H2", "SA", "DA", "HK", "DK", "SQ", "DQ",
            "H7", "H6", "H5", "H4", "S9", "C9", "H3", "C3",
        ]
        all_leads = generate_legal_moves(hand, target=None)
        self.assertGreater(len(all_leads), 10)
        for m in all_leads:
            ev = evaluate_play(
                list(m.cards),
                dict(m.wildcard) if m.wildcard else None,
                hand=hand,
                enforce_straight_order=True,
            )
            self.assertEqual(ev.card_type, m.card_type)

        # Ensure H4,H5,H6,H7,H2 SF was discovered
        self.assertTrue(any(m.card_type == STRAIGHT_FLUSH for m in all_leads))

        # Sequence ordering check: TRIPLE_PAIR / STEEL_PLATE with H2 must put H2 in its rank position
        tp_hand = ["S3", "C3", "S4", "S5", "C5", "H2"]
        tp_moves = [m for m in generate_legal_moves(tp_hand) if m.card_type == TRIPLE_PAIR]
        self.assertTrue(
            any(set(m.cards[0:2]) == {"S3", "C3"} and set(m.cards[2:4]) == {"S4", "H2"} for m in tp_moves)
        )

        # High-A TRIPLE_PAIR (QQKKAA) with H2 -> CA must place H2 in A's slot (indices 4..5), not before Q
        high_tp = ["SQ", "CQ", "SK", "CK", "SA", "H2"]
        high_moves = [m for m in generate_legal_moves(high_tp) if m.card_type == TRIPLE_PAIR]
        self.assertTrue(any(set(m.cards[4:6]) == {"SA", "H2"} for m in high_moves))


if __name__ == "__main__":
    unittest.main()
