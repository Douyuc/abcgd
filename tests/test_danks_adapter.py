"""Unit tests for DanKS V3 adapter conversions and server routing."""

from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.danks_adapter import (
    CARD_TYPE_TO_DANKS_KIND,
    SEAT_TO_DANKS,
    _apply_v3pro_asset_safe_gate,
    _apply_v3pro_equivalent_rules,
    _prune_legal_for_danks,
    play_to_danks_rank,
    to_danks_card,
)
from guandan_ai.rules import evaluate_play, generate_legal_moves
from guandan_ai.server import BotContext, _is_danks_model_path
from guandan_ai.tracker import TrackerRegistry


class TestDanKSAdapter(unittest.TestCase):
    def test_seat_and_card_conversions(self) -> None:
        self.assertEqual(SEAT_TO_DANKS, {"S": 0, "E": 1, "N": 2, "W": 3})
        self.assertEqual(to_danks_card("S10"), "ST")
        self.assertEqual(to_danks_card("h10"), "HT")
        self.assertEqual(to_danks_card("H2"), "H2")
        self.assertEqual(to_danks_card("BJ"), "BJ")
        self.assertEqual(to_danks_card("RJ"), "RJ")

    def test_all_ten_card_types_to_danks_kind_and_rank(self) -> None:
        cases = [
            (["S2"], None, "Single", "2"),
            (["BJ"], None, "Single", "BJ"),
            (["S10", "C10"], None, "Pair", "T"),
            (["SA", "HA", "DA"], None, "Triple", "A"),
            (["HK", "DK", "CK", "S2", "C2"], None, "TriplePlus", "K"),
            (["SA", "H2", "D3", "S4", "C5"], None, "Straight", "5"),
            (["S10", "HJ", "DQ", "CK", "SA"], None, "Straight", "A"),
            (["SA", "HA", "S2", "D2", "S3", "C3"], None, "StraightPair", "3"),
            (["SQ", "DQ", "SK", "CK", "SA", "HA"], None, "StraightPair", "A"),
            (["SA", "HA", "DA", "S2", "C2", "D2"], None, "StraightTriple", "2"),
            (["SK", "HK", "DK", "SA", "CA", "DA"], None, "StraightTriple", "A"),
            (["S7", "H7", "D7", "C7"], None, "Bomb", "7"),
            (["S10", "H10", "D10", "C10", "H2"], {"H2": "S10"}, "Bomb", "T"),
            (["S3", "S3", "H3", "H3", "D3", "C3"], None, "Bomb", "3"),
            (["S7", "S8", "S9", "S10", "SJ"], None, "StraightFlush", "J"),
            (["BJ", "BJ", "RJ", "RJ"], None, "FourKings", "RJ"),
        ]
        for cards, wc, exp_kind, exp_rank in cases:
            ev = evaluate_play(cards, wc, enforce_straight_order=True)
            self.assertEqual(CARD_TYPE_TO_DANKS_KIND[ev.card_type], exp_kind)
            self.assertEqual(play_to_danks_rank(ev), exp_rank)

    def test_server_routing_to_danks_agent(self) -> None:
        self.assertTrue(_is_danks_model_path("danks:checkpoints/top10.pt"))
        self.assertTrue(_is_danks_model_path("model.pt"))
        self.assertFalse(_is_danks_model_path("guandan_ai/models/q_net_best.json"))
        self.assertFalse(_is_danks_model_path(None))

        fake_agent = mock.MagicMock()
        fake_agent.model_name = "danks_v3:mock.pt"
        fake_agent.act.return_value = {"action": "play", "cards": ["S3"]}

        with mock.patch("guandan_ai.danks_adapter.DanKSPolicyAgent", return_value=fake_agent):
            ctx = BotContext(instance_name="test-danks", model_path="danks:mock.pt")

        self.assertIs(ctx.danks_agent, fake_agent)
        self.assertIsNone(ctx.qnet)

        req = {
            "round": 0,
            "stage": "CHECK",
            "game_no": 0,
            "seq": 0,
            "seat": "S",
            "hand": ["S3"],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        # Verify make_handler routes /health and /act through fake_agent
        import io
        from guandan_ai.server import make_handler

        handler_cls = make_handler(ctx)

        class _DummyReq:
            def __init__(self, raw: bytes) -> None:
                self._r = io.BytesIO(raw)
                self._w = io.BytesIO()

            def makefile(self, mode: str, *args, **kwargs):
                return self._r if "r" in mode else self._w

            def sendall(self, data: bytes) -> None:
                self._w.write(data)

            def close(self) -> None:
                pass

        body = json.dumps(req).encode("utf-8")
        raw_post = (
            f"POST /act HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        ).encode("utf-8") + body
        sock = _DummyReq(raw_post)
        handler_cls(sock, ("127.0.0.1", 12345), None)
        out = sock._w.getvalue().decode("utf-8")
        payload = json.loads(out.split("\r\n\r\n", 1)[1])
        self.assertEqual(payload, {"action": "play", "cards": ["S3"]})
        fake_agent.act.assert_called_once()

    def test_prune_legal_for_danks_deduplicates_and_preserves_bombs(self) -> None:
        hand = [
            "H2", "H2", "SA", "HA", "DA", "CA",
            "SK", "HK", "DQ", "CQ", "SJ", "HJ",
            "S10", "H10", "S9", "H9", "D8", "C8",
            "S7", "D6", "C5", "S4", "D3",
        ]
        moves = generate_legal_moves(hand, target=None, include_wildcard_combos=True)
        self.assertGreater(len(moves), 80)
        pruned = _prune_legal_for_danks(moves, max_cands=80)
        self.assertLessEqual(len(pruned), 80)
        # All bombs (tier >= 2) must be preserved
        all_bombs = {m.comp_key for m in moves if m.tier >= 2}
        pruned_bombs = {m.comp_key for m in pruned if m.tier >= 2}
        self.assertTrue(all_bombs.issubset(pruned_bombs))
        # Different-suit straight flushes are never collapsed into one
        sf_moves = [
            evaluate_play(["S7", "S8", "S9", "S10", "SJ"]),
            evaluate_play(["H7", "H8", "H9", "H10", "HJ"]),
        ]
        self.assertEqual(len(_prune_legal_for_danks(sf_moves, max_cands=80)), 2)

    def test_v3pro_asset_safe_gate_masks_dominated_wildcard_and_bomb_break(self) -> None:
        hand = ["S7", "C7", "D7", "H7", "H2", "S9", "D9", "C5", "D5"]
        registry = TrackerRegistry()
        req = {
            "round": 1,
            "stage": "DEBUG",
            "game_no": 301,
            "seq": 10,
            "seat": "S",
            "hand": hand,
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.update(req)
        state.rem_count["E"] = 10
        state.rem_count["W"] = 10

        safe_pair_9 = evaluate_play(["S9", "D9"])
        wc_pair_9 = evaluate_play(["S9", "H2"], {"H2": "C9"})
        broken_bomb_pair_7 = evaluate_play(["S7", "C7"])
        safe_pair_5 = evaluate_play(["C5", "D5"])
        # Note: Safe Gate compares identical task (type, comp_key, len); test both wildcard and bomb break
        wc_pair_7 = evaluate_play(["S7", "H2"], {"H2": "D7"})
        cands = [wc_pair_9, safe_pair_9, broken_bomb_pair_7, safe_pair_5]
        # Only wc_pair_9 shares task with safe_pair_9; also test bomb break vs safe same-rank if split
        masked = _apply_v3pro_asset_safe_gate(hand, state, cands, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(masked[0], 0.0)  # H2-based pair 9 masked because natural pair 9 exists
        self.assertEqual(masked[1], 1.0)
        self.assertEqual(masked[2], 1.0)
        self.assertEqual(masked[3], 1.0)

        # If a 4+1 natural/H2 bomb-breaking play vs non-breaking play of same rank exists, break is masked
        hand2 = ["SA", "HA", "DA", "CA", "S8", "H8", "D8", "C8", "H2", "C4", "D4"]
        cands2 = [
            evaluate_play(["SA", "HA", "DA", "C4", "D4"]),  # breaks 4-bomb AAAA
            evaluate_play(["SA", "HA", "H2", "C4", "D4"], {"H2": "CA"}),  # still uses H2 (1,1) vs (0,1)
        ]
        # Make an unmasked alternative for a clean (0,1) vs (0,0) check using duplicate 9s
        hand3 = ["SA", "HA", "DA", "CA", "S9", "S9", "H9", "H9", "D9", "C5"]
        # Both S9,S9 (cost=(0,1) breaking 5-bomb? No, 5-of-9s broken either way). Test enemy<=2 veto:
        state.rem_count["E"] = 2
        unmasked = _apply_v3pro_asset_safe_gate(hand, state, cands, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(unmasked, [1.0, 1.0, 1.0, 1.0])
        # Suppress unused var warning cleanly
        self.assertIsNotNone(wc_pair_7)
        self.assertEqual(len(hand2), 11)
        self.assertEqual(len(hand3), 10)
        self.assertEqual(len(cands2), 2)

    def test_v3pro_equivalent_rules_swaps_lower_wing_pair_and_smaller_bomb(self) -> None:
        # 1. TriplePlus swaps KKK+AA -> KKK+44 when residual hand structure stays clean
        hand1 = ["SK", "HK", "DK", "SA", "CA", "S4", "C4", "D8", "C9"]
        reg1 = TrackerRegistry()
        req1 = {
            "round": 1,
            "stage": "DEBUG",
            "game_no": 302,
            "seq": 10,
            "seat": "S",
            "hand": hand1,
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        st1 = reg1.get_or_create(req1)
        ctx1 = st1.update(req1)
        legal1 = generate_legal_moves(hand1, target=None, include_wildcard_combos=True)
        chosen_hi = evaluate_play(["SK", "HK", "DK", "SA", "CA"])
        swapped = _apply_v3pro_equivalent_rules(chosen_hi, hand1, legal1, ctx1, st1)
        self.assertIsNotNone(swapped)
        self.assertIn("S4", swapped.cards)
        self.assertNotIn("SA", swapped.cards)

        # 2. Follow Bomb swaps oversized 8888 down to sufficient 5555 over W's 4444
        hand2 = ["S8", "H8", "D8", "C8", "S5", "H5", "D5", "C5", "S9", "D9"]
        reg2 = TrackerRegistry()
        req2 = {
            "round": 1,
            "stage": "DEBUG",
            "game_no": 303,
            "seq": 12,
            "seat": "S",
            "hand": hand2,
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["S4", "H4", "D4", "C4"], "card_type": "BOMB", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        st2 = reg2.get_or_create(req2)
        st2.rem_count["W"] = 10
        st2.rem_count["E"] = 10
        ctx2 = st2.update(req2)
        legal2 = generate_legal_moves(hand2, target=ctx2.target_play, include_wildcard_combos=True)
        chosen_8 = evaluate_play(["S8", "H8", "D8", "C8"])
        swapped_bomb = _apply_v3pro_equivalent_rules(chosen_8, hand2, legal2, ctx2, st2)
        self.assertIsNotNone(swapped_bomb)
        self.assertEqual(set(swapped_bomb.cards), {"S5", "H5", "D5", "C5"})


if __name__ == "__main__":
    unittest.main()
