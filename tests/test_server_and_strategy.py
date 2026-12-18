"""Integration tests for tracker, strategy, decomposer, and HTTP server endpoints."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.decomposer import decompose_hand
from guandan_ai.rules import evaluate_play
from guandan_ai.server import BotContext, ReusableThreadingHTTPServer, make_handler
from guandan_ai.strategy import _determine_role, _score_follow_move, choose_action
from guandan_ai.tracker import TrackerRegistry


class TestTrackerStrategyAndServer(unittest.TestCase):
    def test_appendix_a_fixtures(self) -> None:
        registry = TrackerRegistry()

        # A.1 Leading start of game (27 cards)
        req_a1 = {
            "round": 1,
            "stage": "R1",
            "game_no": 23,
            "seq": 1,
            "seat": "S",
            "hand": [
                "RJ", "RJ", "H2", "C2", "SA", "DA", "DA", "CA", "HK", "DK",
                "SQ", "DQ", "HJ", "DJ", "H10", "D9", "S6", "C6", "S2", "HQ",
                "SJ", "H9", "D9", "H5", "H5", "H3", "C3",
            ],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req_a1)
        ctx = state.update(req_a1)
        self.assertTrue(ctx.is_leading)
        resp1 = choose_action(req_a1, state, ctx)
        self.assertEqual(resp1["action"], "play")
        evaluate_play(resp1["cards"], resp1.get("wildcard"), hand=req_a1["hand"])

        # A.3 Follow against W's pair of 9s
        req_a3 = {
            "round": 1,
            "stage": "R1",
            "game_no": 23,
            "seq": 23,
            "seat": "S",
            "hand": [
                "RJ", "H2", "C2", "SA", "DA", "DA", "CA", "HK", "DK",
                "SQ", "DQ", "H10", "D9", "S2", "HQ", "SJ", "H3", "C3", "D4",
            ],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["S9", "C9"], "card_type": "PAIR", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        ctx3 = state.update(req_a3)
        self.assertFalse(ctx3.is_leading)
        self.assertEqual(state.rem_count["W"], 25)
        resp3 = choose_action(req_a3, state, ctx3)
        self.assertIn(resp3["action"], ("play", "pass"))
        if resp3["action"] == "play":
            evaluate_play(resp3["cards"], resp3.get("wildcard"), hand=req_a3["hand"])

    def test_opening_does_not_waste_big_joker_on_queen(self) -> None:
        """Regression test from Game 7 seq=3: N should not burn RJ on HQ at 27 cards."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 7,
            "seq": 3,
            "seat": "N",
            "hand": [
                "RJ", "H2", "D2", "C2", "C2", "SA", "DA", "SK", "HK", "HK",
                "DK", "DQ", "S10", "H10", "H10", "D10", "S9", "D9", "C9",
                "H8", "H7", "D7", "S5", "H4", "C4", "S3", "C3",
            ],
            "current_trick": [
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "play", "cards": ["D3"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "E", "action": "play", "cards": ["HQ"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        self.assertNotEqual(resp.get("cards"), ["RJ"])

    def test_game9_seq61_attaches_smallest_pair_not_aces(self) -> None:
        """Regression from Game 9 seq=61: 444 must attach 66, NOT SA+DA."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 9,
            "seq": 61,
            "seat": "S",
            "hand": ["RJ", "SA", "DA", "DK", "DK", "H6", "D6", "S4", "H4", "C4"],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [{"seat": "N", "rank": 1}],
            "level": "2",
        }
        state = registry.get_or_create(req)
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        self.assertEqual(resp["action"], "play")
        self.assertNotIn("SA", resp["cards"])
        self.assertNotIn("DA", resp["cards"])

    def test_game9_seq46_does_not_split_trip_aces_over_singleton_two(self) -> None:
        """Regression from Game 9 seq=46: S should not break AAA to play CA."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 9,
            "seq": 46,
            "seat": "S",
            "hand": [
                "RJ", "RJ", "S2", "SA", "DA", "CA", "DK", "DK",
                "S10", "S10", "H6", "D6", "S4", "H4", "C4",
            ],
            "current_trick": [
                {"seat": "E", "action": "play", "cards": ["D5"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["D9"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [{"seat": "N", "rank": 1}],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["E"] = 6
        state.rem_count["W"] = 9
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        if resp["action"] == "play":
            self.assertNotIn(resp["cards"], (["SA"], ["DA"], ["CA"]))

    def test_game10_seq10_does_not_dump_pair_of_twos_in_223344(self) -> None:
        """Regression from Game 10 seq=10: E should not waste S2+D2 inside 223344."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 10,
            "seq": 10,
            "seat": "E",
            "hand": [
                "BJ", "S2", "D2", "DA", "D8", "C8", "S7", "S6", "H6",
                "C6", "S5", "H5", "D5", "D4", "C4", "H3", "D3",
            ],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        self.assertEqual(resp["action"], "play")
        self.assertNotIn("S2", resp["cards"])
        self.assertNotIn("D2", resp["cards"])

    def test_game10_seq16_does_not_burn_ace_and_two_in_a2345(self) -> None:
        """Regression from Game 10 seq=16: W should not dump HA+D2 inside A2345."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 10,
            "seq": 16,
            "seat": "W",
            "hand": [
                "D2", "SA", "HA", "SK", "HK", "CK", "CK", "H10", "D9", "D9",
                "H8", "S7", "H7", "H7", "S6", "S5", "C5", "S4", "D4", "S3", "C3",
            ],
            "current_trick": [
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        self.assertEqual(resp["action"], "play")
        self.assertNotIn("D2", resp["cards"])

    def test_game11_seq25_does_not_break_trip_aces_on_jack(self) -> None:
        """Regression from Game 11 seq=25: S should not break AAA to play CA on DJ."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 11,
            "seq": 25,
            "seat": "S",
            "hand": [
                "RJ", "BJ", "SA", "HA", "CA", "HJ", "DJ", "S10", "D10",
                "H9", "C9", "D8", "C8", "D7", "D7", "H6", "D6",
            ],
            "current_trick": [
                {"seat": "E", "action": "play", "cards": ["S9"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "N", "action": "play", "cards": ["H10"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "W", "action": "play", "cards": ["DJ"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["E"] = 16
        state.rem_count["N"] = 16
        state.rem_count["W"] = 21
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        if resp["action"] == "play":
            self.assertNotIn(resp["cards"], (["SA"], ["HA"], ["CA"]))

    def test_game12_seq46_does_not_beat_partner_ace_with_two(self) -> None:
        """Regression from Game 12 seq=46: E must pass when partner W leads CA and S passes."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 12,
            "seq": 46,
            "seat": "E",
            "hand": ["S2", "D2", "SA", "SK", "S8"],
            "current_trick": [
                {"seat": "N", "action": "play", "cards": ["CK"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "W", "action": "play", "cards": ["CA"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["S"] = 3
        state.rem_count["N"] = 19
        state.rem_count["W"] = 18
        ctx = state.update(req)
        resp = choose_action(req, state, ctx, enable_pimc=True)
        self.assertEqual(resp["action"], "pass")

    def test_game12_seq64_leads_high_single_not_bomb_when_next_has_1_card(self) -> None:
        """Regression from Game 12 seq=64: W must lead HA (not 9999 bomb) when next S has 1 card."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 12,
            "seq": 64,
            "seat": "W",
            "hand": ["HA", "S9", "H9", "D9", "C9", "C7", "D5"],
            "current_trick": [
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["S"] = 1
        state.rem_count["E"] = 4
        state.rem_count["N"] = 12
        ctx = state.update(req)
        resp = choose_action(req, state, ctx, enable_pimc=True)
        self.assertEqual(resp, {"action": "play", "cards": ["HA"]})

    def test_game12_seq72_blocks_1_card_next_opponent_with_highest_single(self) -> None:
        """Regression from Game 12 seq=72: W must play HA (not D5) against S3 when next S has 1 card."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 12,
            "seq": 72,
            "seat": "W",
            "hand": ["HA", "C7", "D5"],
            "current_trick": [
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "play", "cards": ["S3"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["S"] = 1
        state.rem_count["E"] = 4
        state.rem_count["N"] = 6
        ctx = state.update(req)
        resp = choose_action(req, state, ctx, enable_pimc=True)
        self.assertEqual(resp, {"action": "play", "cards": ["HA"]})

    def test_game14_seq22_does_not_waste_5_bomb_on_4_bomb_at_25_cards(self) -> None:
        """Regression from Game 14 seq=22: E (25 cards) must not bomb S's 5555 with 77777."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 14,
            "seq": 22,
            "seat": "E",
            "hand": [
                "D2", "C2", "SK", "HK", "SQ", "HJ", "CJ", "H8", "C8",
                "S7", "S7", "H7", "D7", "C7", "H6", "D6", "S5", "D5",
                "H4", "D4", "D4", "C4", "S3", "H3", "C3",
            ],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "play", "cards": ["C5", "D5", "H5", "S5"], "card_type": "BOMB", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["S"] = 20
        state.rem_count["N"] = 16
        state.rem_count["W"] = 11
        ctx = state.update(req)
        resp = choose_action(req, state, ctx)
        self.assertEqual(resp["action"], "pass")

    def test_game13_seq65_does_not_lead_two_to_feed_1_card_partner(self) -> None:
        """Regression from Game 13 seq=65: S should not lead C2 when 1-card partner N already passed on 2."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 13,
            "seq": 65,
            "seat": "S",
            "hand": ["C2", "DA", "CA", "SK", "CK"],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["N"] = 1
        state.rem_count["E"] = 19
        state.rem_count["W"] = 6
        state.passed_min_endgame[("N", "SINGLE")] = (15,)
        ctx = state.update(req)
        resp = choose_action(req, state, ctx, enable_pimc=True)
        self.assertEqual(resp["action"], "play")
        self.assertNotEqual(resp["cards"], ["C2"])

    def test_game13_n_preserves_natural_straight_flush_over_2_wildcard_sf(self) -> None:
        """Regression from Game 13 N initial 27 cards: preserve DQ in SF and keep >= 3 bombs/SFs."""
        hand = [
            "RJ", "S2", "H2", "H2", "SA", "HA", "HA", "DK", "CK",
            "HQ", "DQ", "DJ", "D10", "S9", "H9", "D9", "C9",
            "S8", "S8", "C8", "D7", "C7", "S6", "S6", "C6", "H5", "C5",
        ]
        plan = decompose_hand(hand)
        self.assertGreaterEqual(plan.bomb_count, 3)
        sf_groups = [g for g in plan.groups if g.card_type == "STRAIGHT_FLUSH"]
        self.assertTrue(
            any("DQ" in g.cards and g.cards.count("H2") <= 1 for g in sf_groups)
        )

        # Without the 9-bomb conflict, natural 0-wildcard D9..DK SF must beat wildcard SF
        clean_hand = ["D9", "D10", "DJ", "DQ", "DK", "HQ", "H2", "H2", "S3", "C3"]
        clean_plan = decompose_hand(clean_hand)
        self.assertTrue(
            any(
                g.card_type == "STRAIGHT_FLUSH"
                and not g.wildcard
                and set(g.cards) == {"D9", "D10", "DJ", "DQ", "DK"}
                for g in clean_plan.groups
            )
        )

    def test_decomposer_speed_on_27_cards(self) -> None:
        hand = [
            "RJ", "H2", "C2", "SA", "DA", "CA", "HK", "DK", "SQ", "DQ",
            "HJ", "DJ", "H10", "S10", "S9", "H8", "H7", "H6", "H5",
            "S6", "C6", "D5", "H5", "S4", "C4", "H3", "C3",
        ]
        t0 = time.perf_counter()
        plan = decompose_hand(hand)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)
        self.assertEqual(sum(len(g.cards) for g in plan.groups), 27)

    def test_http_endpoints_act_and_callback(self) -> None:
        import io

        bot_ctx = BotContext(instance_name="test-A", time_budget_sec=0.8, enable_pimc=True)
        handler_cls = make_handler(bot_ctx)

        def invoke_handler(raw_http: bytes) -> tuple[int, dict[str, str], dict]:
            rfile = io.BytesIO(raw_http)
            wfile = io.BytesIO()

            class FakeRequest:
                def makefile(self, mode: str, *args, **kwargs):
                    return rfile if "r" in mode else wfile

                def sendall(self, data: bytes) -> None:
                    wfile.write(data)

            class FakeHandler(handler_cls):
                def setup(self):
                    self.rfile = rfile
                    self.wfile = wfile

                def finish(self):
                    pass

            FakeHandler(FakeRequest(), ("127.0.0.1", 12345), None)
            raw_resp = wfile.getvalue().decode("utf-8")
            head, body = raw_resp.split("\r\n\r\n", 1)
            lines = head.split("\r\n")
            status = int(lines[0].split()[1])
            headers = {}
            for ln in lines[1:]:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()
            return status, headers, json.loads(body)

        # A.7 CHECK fixture
        check_payload = {
            "round": 0,
            "stage": "CHECK",
            "game_no": 0,
            "seq": 0,
            "seat": "S",
            "hand": [
                "RJ", "SA", "SA", "SK", "HK", "CK", "SQ", "SQ", "SJ",
                "HJ", "CJ", "S10", "H10", "D10", "C10", "S7", "S7", "H7",
                "H7", "D7", "S6", "D6", "C6", "C5", "D3", "D3", "C3",
            ],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        req_bytes = json.dumps(check_payload).encode("utf-8")
        raw_req = (
            f"POST /act HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(req_bytes)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + req_bytes
        status, headers, body = invoke_handler(raw_req)
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertEqual(headers.get("connection", "").lower(), "close")
        self.assertEqual(body["action"], "play")
        evaluate_play(body["cards"], body.get("wildcard"), hand=check_payload["hand"])

        # /callback test
        cb_payload = {
            "round": 1,
            "stage": "R1",
            "game_no": 1,
            "seq": 1,
            "seat": "S",
            "success": True,
            "reason": None,
            "message": "出牌成功",
        }
        cb_bytes = json.dumps(cb_payload).encode("utf-8")
        raw_cb = (
            f"POST /callback HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(cb_bytes)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + cb_bytes
        cb_status, _, _ = invoke_handler(raw_cb)
        self.assertEqual(cb_status, 200)

    def test_partner_finished_unlocks_sprint_bomb(self) -> None:
        """When partner finished #1, a non-breaking bomb to take lead at <=11c enemy should be allowed."""
        registry = TrackerRegistry()
        hand = ["S9", "H9", "D9", "C9", "SK", "DK", "CQ", "DQ", "C5", "D5"]
        req = {
            "round": 1,
            "stage": "DEBUG",
            "game_no": 201,
            "seq": 40,
            "seat": "S",
            "hand": hand,
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["HA"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [{"seat": "N", "rank": 1}],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["E"] = 10
        state.rem_count["W"] = 10
        ctx = state.update(req)
        state.rem_count["E"] = 10
        state.rem_count["W"] = 10
        plan_before = decompose_hand(hand, max_nodes=80)
        role = _determine_role(plan_before, state)
        bomb_play = evaluate_play(["S9", "H9", "D9", "C9"], None, hand=hand)
        score = _score_follow_move(bomb_play, hand, plan_before, ctx, state, role)
        self.assertGreater(score, 0.0)

    def test_tracker_registry_clears_previous_game_immediately(self) -> None:
        """Page 5/24 compliance: no cross-game state is retained once game_no advances."""
        registry = TrackerRegistry()
        base_req = {
            "round": 1,
            "stage": "R1",
            "game_no": 1,
            "seq": 1,
            "seat": "S",
            "hand": ["S3", "C3"],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        registry.get_or_create(base_req)
        self.assertEqual(len(registry._states), 1)
        next_req = dict(base_req, game_no=2)
        registry.get_or_create(next_req)
        self.assertEqual(len(registry._states), 1)
        self.assertIn((1, "R1", 2, "S"), registry._states)

    def test_enemy_finished_stopper_unlocks_anti_double_down_bomb(self) -> None:
        """When an enemy finished #1 (STOPPER role), bombing the remaining 9-card enemy is unlocked."""
        registry = TrackerRegistry()
        hand = ["S9", "H9", "D9", "C9", "SK", "DK", "CQ", "DQ", "C5", "D5", "S4", "H3"]
        req = {
            "round": 1,
            "stage": "DEBUG",
            "game_no": 202,
            "seq": 42,
            "seat": "S",
            "hand": hand,
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["HA"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [{"seat": "E", "rank": 1}],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["W"] = 10
        state.rem_count["N"] = 15
        ctx = state.update(req)
        state.rem_count["W"] = 9
        state.rem_count["N"] = 15
        plan_before = decompose_hand(hand, max_nodes=80)
        role = _determine_role(plan_before, state)
        self.assertEqual(role, "STOPPER")
        bomb_play = evaluate_play(["S9", "H9", "D9", "C9"], None, hand=hand)
        score = _score_follow_move(bomb_play, hand, plan_before, ctx, state, role)
        self.assertGreater(score, 0.0)

    def test_tracker_registry_clears_previous_game_immediately(self) -> None:
        """Page 5/24 compliance: no cross-game state is retained once game_no advances."""
        registry = TrackerRegistry()
        base_req = {
            "round": 1,
            "stage": "R1",
            "game_no": 1,
            "seq": 1,
            "seat": "S",
            "hand": ["S3", "C3"],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        registry.get_or_create(base_req)
        self.assertEqual(len(registry._states), 1)
        next_req = dict(base_req, game_no=2)
        registry.get_or_create(next_req)
        self.assertEqual(len(registry._states), 1)
        self.assertIn((1, "R1", 2, "S"), registry._states)


if __name__ == "__main__":
    unittest.main()
