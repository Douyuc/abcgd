"""Tests for PurePythonQNet inference, PyTorch parity, Game 15-16 regressions, and zero-violation NN games."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.decomposer import decompose_hand
from guandan_ai.features import (
    ACTION_DIM,
    CROSS_PAIRS,
    STATE_DIM,
    extract_action_features,
    extract_state_features,
    prune_candidates_for_nn,
)
from guandan_ai.cards import card_power
from guandan_ai.nn_eval import PurePythonLinearScorer, PurePythonQNet
from guandan_ai.rules import SINGLE, evaluate_play, generate_legal_moves
from guandan_ai.strategy import _sample_determinization, choose_action
from guandan_ai.tracker import TrackerRegistry
from scripts.simulate_match import (
    GreedyBaselineAgent,
    StrategicAgentWrapper,
    simulate_single_game,
)


def _make_dummy_qnet_dict(seed: int = 7) -> dict:
    rng = random.Random(seed)
    h1, h2 = 96, 48
    return {
        "name": "dummy_test_qnet",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "hidden1": h1,
        "hidden2": h2,
        "w_s": [[rng.uniform(-0.08, 0.08) for _ in range(STATE_DIM)] for _ in range(h1)],
        "w_a": [[rng.uniform(-0.08, 0.08) for _ in range(ACTION_DIM)] for _ in range(h1)],
        "b1": [rng.uniform(-0.05, 0.05) for _ in range(h1)],
        "w2": [[rng.uniform(-0.08, 0.08) for _ in range(h1)] for _ in range(h2)],
        "b2": [rng.uniform(-0.05, 0.05) for _ in range(h2)],
        "w3": [rng.uniform(-0.08, 0.08) for _ in range(h2)],
        "b3": rng.uniform(-0.05, 0.05),
    }


class TestNNAndRegressions(unittest.TestCase):
    def test_game15_seq1_preserves_natural_7777_bomb(self) -> None:
        """Regression from Game 15 seq=1: S must not break 7777 bomb to lead a 5-9 straight."""
        registry = TrackerRegistry()
        # Reconstruct Game 15 seq=1 exact S hand type containing H7,D7,D7,C7 and 5-9 straight
        hand = [
            "RJ", "S2", "C2", "SA", "DK", "SQ", "HQ", "DQ", "HJ", "D10",
            "C9", "D8", "H7", "D7", "D7", "C7", "H6", "S5", "S4", "H4",
            "D4", "H3", "H3", "C3", "C3", "S6", "D6",
        ]
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 15,
            "seq": 1,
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
        ctx = state.update(req)
        resp = choose_action(req, state, ctx, enable_pimc=False)
        self.assertEqual(resp["action"], "play")
        played_sevens = sum(1 for c in resp["cards"] if c.endswith("7"))
        # Either plays 7777 as a bomb itself (not likely at seq=1) or leaves all four 7s intact
        self.assertIn(played_sevens, (0, 4))

    def test_game16_seq82_overtakes_partner_to_win_in_1_turn(self) -> None:
        """Regression from Game 16 seq=82: E holding SK,CK,D2 must overtake W's S10 with D2."""
        registry = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 16,
            "seq": 82,
            "seat": "E",
            "hand": ["D2", "SK", "CK"],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["S10"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        state = registry.get_or_create(req)
        state.rem_count["W"] = 2
        state.rem_count["S"] = 5
        state.rem_count["N"] = 10
        ctx = state.update(req)
        resp = choose_action(req, state, ctx, enable_pimc=True)
        self.assertEqual(resp, {"action": "play", "cards": ["D2"]})

    def test_feature_extraction_and_pure_python_qnet_speed(self) -> None:
        """Worst-case 27-card opening lookahead + PurePythonQNet eval must run well within budget."""
        registry = TrackerRegistry()
        hand = [
            "RJ", "H2", "C2", "SA", "DA", "CA", "HK", "DK", "SQ", "DQ",
            "HJ", "DJ", "H10", "S10", "S9", "H8", "H7", "H6", "H5",
            "S6", "C6", "D5", "H5", "S4", "C4", "H3", "C3",
        ]
        req = {
            "round": 1,
            "stage": "R1",
            "game_no": 1,
            "seq": 1,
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
        ctx = state.update(req)
        qnet = PurePythonQNet(_make_dummy_qnet_dict())

        from guandan_ai.strategy import evaluate_candidates_with_lookahead

        t0 = time.perf_counter()
        legal = generate_legal_moves(hand, target=None, include_wildcard_combos=True)
        plan = decompose_hand(hand, max_nodes=80)
        cands = prune_candidates_for_nn(legal, plan, max_cands=28)
        h_scores, plan_afters = evaluate_candidates_with_lookahead(
            hand, plan, state, ctx, cands, max_nodes=25
        )
        best_h = max(h_scores)
        order = sorted(range(len(h_scores)), key=lambda i: h_scores[i], reverse=True)
        h_ranks = [0] * len(h_scores)
        for rk, idx in enumerate(order):
            h_ranks[idx] = rk
        s_vec, cache = extract_state_features(hand, plan, state, ctx, legal, seq=1)
        a_vecs = [
            extract_action_features(
                m, hand, plan, state, ctx, cache, plan_after=pa, heur_score=hs, best_heur_score=best_h, heur_rank=hr
            )
            for m, pa, hs, hr in zip(cands, plan_afters, h_scores, h_ranks)
        ]
        scores = qnet.score_batch(s_vec, a_vecs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(len(s_vec), STATE_DIM)
        self.assertEqual(len(scores), len(cands))
        self.assertLess(elapsed_ms, 250.0)

    def test_pure_python_qnet_zero_violations_4_games(self) -> None:
        """PurePythonQNet integrated with choose_action must play 4 full games with 0 violations."""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(_make_dummy_qnet_dict(seed=99), tf)
            tmp_path = tf.name
        try:
            qnet = PurePythonQNet.from_json(tmp_path)
            for i in range(4):
                agents = {
                    "S": StrategicAgentWrapper(time_budget_sec=0.5, enable_pimc=False, qnet=qnet),
                    "N": StrategicAgentWrapper(time_budget_sec=0.5, enable_pimc=False, qnet=qnet),
                    "E": GreedyBaselineAgent(),
                    "W": GreedyBaselineAgent(),
                }
                res = simulate_single_game(agents, game_no=i + 1, seed=500 + i)
                self.assertEqual(res["violations"]["SN"], 0)
                self.assertEqual(res["violations"]["WE"], 0)
        finally:
            os.remove(tmp_path)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_pytorch_and_pure_python_qnet_numerical_parity(self) -> None:
        """SplitActionValueNet JSON export loaded by PurePythonQNet must match PyTorch within 1e-4."""
        import torch
        from training.model import SplitActionValueNet

        torch.manual_seed(123)
        pt_net = SplitActionValueNet(STATE_DIM, ACTION_DIM, hidden1=96, hidden2=48, dropout=0.25)
        pt_net.eval()

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tmp_path = tf.name
        try:
            pt_net.export_to_json(tmp_path, name="parity_test")
            py_net = PurePythonQNet.from_json(tmp_path)

            s_vec = [random.Random(1).uniform(-1.0, 1.0) for _ in range(STATE_DIM)]
            a_vecs = [
                [random.Random(2 + k).uniform(-1.0, 1.0) for _ in range(ACTION_DIM)]
                for k in range(12)
            ]

            with torch.no_grad():
                pt_scores = pt_net.score_candidates(
                    torch.tensor(s_vec, dtype=torch.float32),
                    torch.tensor(a_vecs, dtype=torch.float32),
                ).tolist()
            py_scores = py_net.score_batch(s_vec, a_vecs)

            for a, b in zip(pt_scores, py_scores):
                self.assertAlmostEqual(a, b, delta=1e-4)
        finally:
            os.remove(tmp_path)

    @unittest.skipIf(importlib.util.find_spec("torch") is None, "torch not installed")
    def test_pytorch_and_pure_python_linear_parity(self) -> None:
        """LinearResidualScorer JSON export loaded by PurePythonLinearScorer must match PyTorch within 1e-4."""
        import torch
        from training.model import LinearResidualScorer

        torch.manual_seed(321)
        pt_lin = LinearResidualScorer(ACTION_DIM, CROSS_PAIRS)
        with torch.no_grad():
            pt_lin.w_a.normal_(0.0, 0.2)
            pt_lin.w_cross.normal_(0.0, 0.2)
            pt_lin.pass_bias.fill_(-0.35)
            pt_lin.bias.fill_(0.12)
        pt_lin.eval()

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tmp_path = tf.name
        try:
            pt_lin.export_to_json(tmp_path, name="linear_parity")
            py_lin = PurePythonQNet.from_json(tmp_path)
            self.assertIsInstance(py_lin, PurePythonLinearScorer)

            s_vec = [random.Random(10).uniform(-1.0, 1.0) for _ in range(STATE_DIM)]
            a_vecs = [
                [random.Random(20 + k).uniform(-1.0, 1.0) for _ in range(ACTION_DIM)]
                for k in range(12)
            ]
            # Ensure first action mimics PASS (index 0 > 0.5)
            a_vecs[0][0] = 1.0
            a_vecs[1][0] = 0.0

            with torch.no_grad():
                pt_scores = pt_lin.score_candidates(
                    torch.tensor(s_vec, dtype=torch.float32),
                    torch.tensor(a_vecs, dtype=torch.float32),
                ).tolist()
            py_scores = py_lin.score_batch(s_vec, a_vecs)

            for a, b in zip(pt_scores, py_scores):
                self.assertAlmostEqual(a, b, delta=1e-4)
        finally:
            os.remove(tmp_path)

    def _make_neutral_linear_scorer(self) -> PurePythonLinearScorer:
        w_a = [0.0] * ACTION_DIM
        w_a[76] = 0.2  # Gentle heuristic alignment
        return PurePythonLinearScorer(
            {
                "model_type": "linear_residual",
                "name": "test_neutral_lin",
                "action_dim": ACTION_DIM,
                "cross_pairs": CROSS_PAIRS,
                "w_a": w_a,
                "w_cross": [0.0] * len(CROSS_PAIRS),
                "pass_bias": 0.0,
                "bias": 0.0,
            }
        )

    def test_game17_seq81_bombs_with_5J_to_lock_4card_opponent(self) -> None:
        """Regression from Game 17 seq=81: S (HK,HK + 5-J bomb) must bomb 4-card W's HQ,HQ."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 17,
            "seq": 81,
            "seat": "S",
            "hand": ["HK", "HK", "SJ", "HJ", "HJ", "DJ", "CJ"],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["HQ", "HQ"], "card_type": "PAIR", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["W"] = 4
            state.rem_count["E"] = 12
            state.rem_count["N"] = 9
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=True, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            ev = evaluate_play(resp["cards"], resp.get("wildcard"), hand=req["hand"])
            self.assertGreaterEqual(ev.tier, 2)
            self.assertEqual(len(resp["cards"]), 5)

    def test_game18_seq62_does_not_split_6_nine_bomb_into_4_nine(self) -> None:
        """Regression from Game 18 seq=62: E holding 6 nines must never split into a 4-nine bomb."""
        hand = ["S9", "S9", "D9", "D9", "C9", "C9", "S6", "D6", "C6", "C6", "D4", "H3"]
        lin = self._make_neutral_linear_scorer()
        # Test both leading and following a weaker 4-bomb
        for trick in (
            [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "play", "cards": ["S3", "H3", "D3", "C3"], "card_type": "BOMB", "wildcard": {}},
            ],
        ):
            req = {
                "round": 0,
                "stage": "DEBUG",
                "game_no": 18,
                "seq": 62,
                "seat": "E",
                "hand": hand,
                "current_trick": trick,
                "finished": [],
                "level": "2",
            }
            for qnet in (None, lin):
                reg = TrackerRegistry()
                state = reg.get_or_create(req)
                state.rem_count["S"] = 5
                state.rem_count["N"] = 11
                state.rem_count["W"] = 18
                ctx = state.update(req)
                resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
                if resp["action"] == "play":
                    nines_played = sum(1 for c in resp["cards"] if c.endswith("9"))
                    self.assertNotIn(nines_played, (1, 2, 3, 4, 5))

    def test_game18_w_stopper_does_not_zombie_pass_with_trips_and_bomb(self) -> None:
        """Regression from Game 18 seq=78: STOPPER W with 5-10 bomb + AAA + QQQ must beat 888+66."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 18,
            "seq": 78,
            "seat": "W",
            "hand": [
                "SA", "HA", "CA", "HQ", "HQ", "CQ", "H2",
                "S10", "S10", "H10", "C10", "S8", "C8", "D6", "S5", "D5", "C4",
            ],
            "current_trick": [
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "play", "cards": ["S8", "D8", "C8", "H6", "D6"], "card_type": "TRIPLET_WITH_PAIR", "wildcard": {}},
            ],
            "finished": [{"seat": "S", "rank": 1}],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["N"] = 6
            state.rem_count["E"] = 10
            state.rem_count["S"] = 0
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")

    def test_game20_seq42_does_not_waste_h2_as_single(self) -> None:
        """Regression from Game 20 seq=42: W (12 cards) must not dump H2 as a plain single."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 20,
            "seq": 42,
            "seat": "W",
            "hand": [
                "RJ", "BJ", "BJ", "S2", "H2", "DA", "CA", "SJ", "HJ", "DJ", "S10", "H9",
            ],
            "current_trick": [
                {"seat": "S", "action": "play", "cards": ["HA"], "card_type": "SINGLE", "wildcard": {}},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [{"seat": "E", "rank": 1}],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 19
            state.rem_count["N"] = 20
            state.rem_count["E"] = 0
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertNotEqual(resp.get("cards"), ["H2"])

    def test_game22_seq58_leads_control_pair_of_twos_before_five(self) -> None:
        """Regression from Game 22 seq=58: E holding S2,D2,S5 vs 6-card S must lead S2,D2 first."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 22,
            "seq": 58,
            "seat": "E",
            "hand": ["S2", "D2", "S5"],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 6
            state.rem_count["N"] = 12
            state.rem_count["W"] = 20
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=True, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertEqual(set(resp["cards"]), {"S2", "D2"})

    def test_game24_seq51_does_not_burn_wildcard_bomb_at_17_cards(self) -> None:
        """Regression from Game 24 seq=51: E must not burn S4,H4,D4,H2 bomb when N has 17 cards."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 24,
            "seq": 51,
            "seat": "E",
            "hand": [
                "H2", "SA", "DA", "CA", "CA", "D10", "S7", "H6", "H6", "C6",
                "S5", "D5", "D5", "S4", "H4", "D4", "D3",
            ],
            "current_trick": [
                {"seat": "N", "action": "play", "cards": ["C8", "D9", "H10", "SJ", "SQ"], "card_type": "STRAIGHT", "wildcard": {}},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [{"seat": "S", "rank": 1}],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["N"] = 17
            state.rem_count["W"] = 11
            state.rem_count["S"] = 0
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "pass")

    def test_game28_seq70_leads_triplet_with_pair_not_vulnerable_single_two(self) -> None:
        """Regression from Game 28 seq=70: E holding S2 + 444+88 must lead 444+88 when BJ/RJ unseen."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 28,
            "seq": 70,
            "seat": "E",
            "hand": ["S2", "S4", "H4", "D4", "C8", "D8"],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 5
            state.rem_count["N"] = 10
            state.rem_count["W"] = 8
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertEqual(sorted(resp["cards"]), sorted(["S4", "H4", "D4", "C8", "D8"]))

    def test_game32_seq71_does_not_split_pair_of_twos_with_2_turns_left(self) -> None:
        """Regression from Game 32 seq=71: W holding S2,C2 + JJQQKK must not split 22 vs single H8."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 32,
            "seq": 71,
            "seat": "W",
            "hand": ["S2", "C2", "SJ", "HJ", "SQ", "HQ", "SK", "HK"],
            "current_trick": [
                {"seat": "N", "action": "play", "cards": ["H8"], "card_type": "SINGLE", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 6
            state.rem_count["N"] = 5
            state.rem_count["E"] = 7
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "pass")

    def test_constrained_determinization_respects_passed_max_single(self) -> None:
        """Constrained PIMC determinization must push >p singles away from a seat that passed SINGLE(p)."""
        from collections import Counter

        reg = TrackerRegistry()
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 99,
            "seq": 10,
            "seat": "S",
            "hand": ["S3", "H3", "D3", "C3"],
            "current_trick": [],
            "finished": [],
            "level": "2",
        }
        state = reg.get_or_create(req)
        state.update(req)
        pool_cards = [
            "SA", "S2", "BJ", "RJ",
            "S4", "H4", "D5", "C5", "S6", "H6", "D7", "C7", "S8", "H8", "D9",
        ]
        state.unknown_pool = Counter(pool_cards)
        state.rem_count = {"S": 4, "E": 5, "N": 5, "W": 5}
        state.passed_max_key[("E", SINGLE)] = (13,)  # Passed K

        high_in_e = 0
        total_high_slots = 0
        expected_counter = Counter(pool_cards)
        for seed in range(100):
            det = _sample_determinization(req["hand"], state, random.Random(seed))
            self.assertEqual(len(det["E"]), 5)
            self.assertEqual(len(det["N"]), 5)
            self.assertEqual(len(det["W"]), 5)
            self.assertEqual(Counter(det["E"] + det["N"] + det["W"]), expected_counter)
            high_in_e += sum(1 for c in det["E"] if card_power(c) > 13)
            total_high_slots += 4
        # Without constraint: ~33% per high card in E; with 85% swap-out: ~5%
        self.assertLess(high_in_e / total_high_slots, 0.15)

    def test_w4_game02_seq82_blocks_3card_enemy_with_high_pair_kings(self) -> None:
        """Regression from Wave 4 G02 seq=82: E holding KK+88 vs S's 77 (N has 3 cards) must play KK."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 42,
            "seq": 82,
            "seat": "E",
            "hand": ["SK", "HK", "D8", "C8"],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["H4", "C4"], "card_type": "PAIR", "wildcard": {}},
                {"seat": "S", "action": "play", "cards": ["H7", "S7"], "card_type": "PAIR", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["N"] = 3
            state.rem_count["W"] = 2
            state.rem_count["S"] = 3
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertEqual(sorted(resp["cards"]), sorted(["HK", "SK"]))

    def test_game34_seq20_does_not_dump_pair_of_twos_as_triplet_wing(self) -> None:
        """Regression from Game 34 seq=20: W (6 cards) must not dump S2,D2 as wing of KKK."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 34,
            "seq": 20,
            "seat": "W",
            "hand": ["S2", "D2", "HA", "HK", "DK", "CK"],
            "current_trick": [
                {"seat": "S", "action": "play", "cards": ["DQ", "HQ", "SQ", "D4", "H4"], "card_type": "TRIPLET_WITH_PAIR", "wildcard": {}},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 17
            state.rem_count["E"] = 27
            state.rem_count["N"] = 27
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "pass")

    def test_game37_seq23_does_not_early_bomb_straight_at_24_cards(self) -> None:
        """Regression from Game 37 seq=23: N(24) must not burn 4444 bomb on W(25)'s straight."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 37,
            "seq": 23,
            "seat": "N",
            "hand": [
                "HA", "DA", "CA", "HJ", "DJ", "H10", "S9", "D9", "C9",
                "H8", "D8", "C8", "C6", "C6", "S5", "C5", "D4", "D4",
                "C4", "C4", "S3", "D3", "D3", "C3",
            ],
            "current_trick": [
                {"seat": "W", "action": "play", "cards": ["H3", "S4", "C5", "D6", "H7"], "card_type": "STRAIGHT", "wildcard": {}},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 26
            state.rem_count["E"] = 26
            state.rem_count["W"] = 20
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "pass")

    def test_game38_seq62_leads_triple_pair_not_single_four(self) -> None:
        """Regression from Game 38 seq=62: E(22) must lead JJQQKK TRIPLE_PAIR, not single H4/H3."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 38,
            "seq": 62,
            "seat": "E",
            "hand": [
                "D2", "D2", "DK", "CK", "SQ", "HQ", "DJ", "CJ", "S10",
                "D10", "C10", "C10", "D8", "C8", "S7", "D7", "C7", "C7",
                "D5", "D5", "H4", "H3",
            ],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 15
            state.rem_count["N"] = 15
            state.rem_count["W"] = 12
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertEqual(sorted(resp["cards"]), sorted(["DJ", "CJ", "SQ", "HQ", "DK", "CK"]))

    def test_w5_game12_seq52_does_not_overtake_partner_triplet_with_pair(self) -> None:
        """Regression from Wave 5 G12 seq=52: W(18c) must pass when partner E leads 101010+55."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 52,
            "seq": 52,
            "seat": "W",
            "hand": [
                "S2", "D2", "HQ", "DQ", "CQ", "S10", "S10", "D9", "C9",
                "C9", "S8", "D8", "D8", "S7", "H7", "C7", "D3", "C3",
            ],
            "current_trick": [
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "play", "cards": ["H10", "C10", "C10", "S5", "H5"], "card_type": "TRIPLET_WITH_PAIR", "wildcard": {}},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["E"] = 19
            state.rem_count["N"] = 18
            state.rem_count["S"] = 18
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "pass")

    def test_w5_game13_seq92_does_not_lead_sf_with_16_cards(self) -> None:
        """Regression from Wave 5 G13 seq=92: S(16c) must not lead H4,H5,H6,H2,H8 Straight Flush."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 53,
            "seq": 92,
            "seat": "S",
            "hand": [
                "H2", "SJ", "SJ", "HJ", "DJ", "S10", "H10", "H10",
                "C10", "S8", "H8", "C8", "H6", "H5", "S4", "H4",
            ],
            "current_trick": [
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["E"] = 14
            state.rem_count["N"] = 6
            state.rem_count["W"] = 12
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            ev = evaluate_play(resp["cards"], resp.get("wildcard"), hand=req["hand"])
            self.assertEqual(ev.tier, 1)

    def test_w6_game04_seq60_does_not_split_four_aces_bomb_into_pair(self) -> None:
        """Regression from Wave 6 G04 seq=60: W(9c) holding AAAA+666+K+8 must not split AAAA into PAIR(AA)."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 64,
            "seq": 60,
            "seat": "W",
            "hand": ["SA", "HA", "DA", "CA", "CK", "C8", "S6", "S6", "C6"],
            "current_trick": [
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 3
            state.rem_count["E"] = 13
            state.rem_count["N"] = 7
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertFalse(
                len(resp["cards"]) == 2 and all(c.endswith("A") for c in resp["cards"])
            )

    def test_w7_g3_seq51_bombs_5card_prev_enemy_bomb_to_block_head_win(self) -> None:
        """Regression from Wave 7 G3 seq=51: N(20c) with Heart SF must crush prev-enemy E(5c)'s AAAA."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 73,
            "seq": 51,
            "seat": "N",
            "hand": [
                "H2", "HA", "HK", "HQ", "HJ", "S10", "D10", "C10",
                "S9", "H9", "D8", "C8", "S7", "D7", "S6", "H6",
                "D4", "C4", "S3", "D3",
            ],
            "current_trick": [
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "play", "cards": ["SJ", "HJ", "DJ", "CJ"], "card_type": "BOMB", "wildcard": {}},
                {"seat": "E", "action": "play", "cards": ["CA", "DA", "HA", "SA"], "card_type": "BOMB", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["E"] = 5
            state.rem_count["S"] = 5
            state.rem_count["W"] = 18
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            ev = evaluate_play(resp["cards"], resp.get("wildcard"), hand=req["hand"])
            self.assertEqual(ev.card_type, "STRAIGHT_FLUSH")

    def test_w7_g4_seq46_bombs_1card_prev_enemy_bomb_to_block_head_win(self) -> None:
        """Regression from Wave 7 G4 seq=46: E(15c) with AAAA must crush prev-enemy S(1c)'s JJJJ."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 74,
            "seq": 46,
            "seat": "E",
            "hand": [
                "SA", "HA", "DA", "CA", "SQ", "DQ", "D9", "C9",
                "H7", "S6", "D5", "C5", "S4", "H4", "D3",
            ],
            "current_trick": [
                {"seat": "N", "action": "pass", "cards": None, "card_type": None},
                {"seat": "W", "action": "play", "cards": ["H9", "H9", "D9", "H2"], "card_type": "BOMB", "wildcard": {"H2": "C9"}},
                {"seat": "S", "action": "play", "cards": ["CJ", "DJ", "HJ", "SJ"], "card_type": "BOMB", "wildcard": {}},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["S"] = 1
            state.rem_count["N"] = 16
            state.rem_count["W"] = 11
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertEqual(sorted(resp["cards"]), ["CA", "DA", "HA", "SA"])

    def test_w7_g5_seq55_leads_non_single_vs_1card_next_enemy(self) -> None:
        """Regression from Wave 7 G5 seq=55: N leading vs 1-card next enemy W must not lead CA over a pair."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 75,
            "seq": 55,
            "seat": "N",
            "hand": ["CA", "SK", "HK", "D9", "C9", "S8", "H8", "D5", "C5"],
            "current_trick": [
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["W"] = 1
            state.rem_count["S"] = 11
            state.rem_count["E"] = 22
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertNotEqual(len(resp["cards"]), 1)

    def test_w8_g5_seq47_leads_pair_of_jokers_not_single_vs_1card_next_enemy(self) -> None:
        """Regression from Wave 8 G5 seq=47: N holding RJ,RJ,BJ + pairs vs 1-card W must lead a pair, not split RJ."""
        req = {
            "round": 0,
            "stage": "DEBUG",
            "game_no": 85,
            "seq": 47,
            "seat": "N",
            "hand": ["RJ", "RJ", "BJ", "DJ", "S9", "H9", "D6", "C6", "S4"],
            "current_trick": [
                {"seat": "W", "action": "pass", "cards": None, "card_type": None},
                {"seat": "S", "action": "pass", "cards": None, "card_type": None},
                {"seat": "E", "action": "pass", "cards": None, "card_type": None},
            ],
            "finished": [],
            "level": "2",
        }
        lin = self._make_neutral_linear_scorer()
        for qnet in (None, lin):
            reg = TrackerRegistry()
            state = reg.get_or_create(req)
            state.rem_count["W"] = 1
            state.rem_count["S"] = 14
            state.rem_count["E"] = 19
            ctx = state.update(req)
            resp = choose_action(req, state, ctx, enable_pimc=False, qnet=qnet)
            self.assertEqual(resp["action"], "play")
            self.assertNotEqual(len(resp["cards"]), 1)


if __name__ == "__main__":
    unittest.main()
