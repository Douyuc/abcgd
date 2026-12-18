"""Local 4-seat referee & match simulator matching the exact competition protocol."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.cards import (
    FULL_DECK_CARDS,
    NEXT_SEAT_MAP,
    PARTNER_MAP,
    SEATS,
    sort_cards_asc,
    sort_hand,
)
from guandan_ai.rules import (
    EvaluatedPlay,
    RuleViolation,
    can_beat,
    evaluate_play,
    generate_legal_moves,
)
from guandan_ai.strategy import choose_action
from guandan_ai.tracker import TrackerRegistry


class GreedyBaselineAgent:
    """Simple baseline opponent for benchmarking (leads smallest/multi-card, beats minimally)."""

    def act(self, req: dict) -> dict:
        hand = req["hand"]
        trick = req["current_trick"]
        plays = []
        for e in trick:
            if e["action"] == "play" and e["cards"]:
                plays.append((e["seat"], evaluate_play(e["cards"], e.get("wildcard"), enforce_straight_order=False)))

        if not plays:
            moves = generate_legal_moves(hand, target=None, include_wildcard_combos=False)
            moves.sort(key=lambda m: (m.tier > 1, -len(m.cards), m.comp_key))
            return moves[0].to_payload()

        win_seat, target = max(plays, key=lambda x: (x[1].tier, x[1].comp_key))
        if win_seat == PARTNER_MAP[req["seat"]]:
            return {"action": "pass"}

        moves = generate_legal_moves(hand, target=target, include_wildcard_combos=False)
        if not moves:
            return {"action": "pass"}
        moves.sort(key=lambda m: (m.tier, len(m.cards), m.comp_key))
        best = moves[0]
        if best.tier >= 2 and target.tier == 1:
            return {"action": "pass"}
        return best.to_payload()


class StrategicAgentWrapper:
    """Independent per-seat agent wrapping our TrackerRegistry + choose_action."""

    def __init__(
        self,
        time_budget_sec: float = 0.8,
        enable_pimc: bool = True,
        qnet: object | None = None,
        nn_temperature: float = 0.0,
        nn_epsilon: float = 0.0,
        rng: random.Random | None = None,
    ) -> None:
        self.registry = TrackerRegistry()
        self.time_budget_sec = time_budget_sec
        self.enable_pimc = enable_pimc
        self.qnet = qnet
        self.nn_temperature = nn_temperature
        self.nn_epsilon = nn_epsilon
        self.rng = rng

    def act(self, req: dict) -> dict:
        state = self.registry.get_or_create(req)
        ctx = state.update(req)
        return choose_action(
            req,
            state,
            ctx,
            time_budget_sec=self.time_budget_sec,
            enable_pimc=self.enable_pimc,
            qnet=self.qnet,
            nn_temperature=self.nn_temperature,
            nn_epsilon=self.nn_epsilon,
            rng=self.rng,
        )


def _trick_view_for_seat(seat: str, trick_state: dict[str, dict]) -> list[dict]:
    """Build current_trick in [next, partner, prev] order with pass placeholders."""
    order = []
    cur = NEXT_SEAT_MAP[seat]
    for _ in range(3):
        entry = trick_state.get(cur)
        if entry is None:
            order.append({"seat": cur, "action": "pass", "cards": None, "card_type": None})
        else:
            order.append(entry)
        cur = NEXT_SEAT_MAP[cur]
    return order


def simulate_single_game(
    agents: dict[str, object],
    game_no: int,
    seed: int,
    round_no: int = 1,
    stage: str = "R1",
    initial_hands: dict[str, list[str]] | None = None,
) -> dict:
    """Run one complete 4-seat game under exact Chapter 4 referee rules."""
    if initial_hands is not None:
        hands = {s: sort_hand(list(initial_hands[s])) for s in SEATS}
    else:
        rng = random.Random(seed)
        deck = list(FULL_DECK_CARDS)
        rng.shuffle(deck)
        hands = {
            "S": sort_hand(deck[0:27]),
            "E": sort_hand(deck[27:54]),
            "N": sort_hand(deck[54:81]),
            "W": sort_hand(deck[81:108]),
        }

    finished: list[dict] = []
    finished_set: set[str] = set()
    trick_state: dict[str, dict] = {}
    winning_seat: str | None = None
    target_play: EvaluatedPlay | None = None
    pass_streak = 0
    seq = 1
    cur_seat = "S"  # Rule 4.8.3: S always leads first

    violations = {"SN": 0, "WE": 0}
    max_act_ms = 0.0

    def team_of(s: str) -> str:
        return "SN" if s in ("S", "N") else "WE"

    def is_over() -> bool:
        if len(finished) >= 3:
            return True
        if len(finished) == 2:
            if team_of(finished[0]["seat"]) == team_of(finished[1]["seat"]):
                return True
        return False

    while seq <= 1000 and not is_over():
        # Skip finished seats; handle 接风 when turn loops back to winning_seat
        while cur_seat in finished_set:
            if cur_seat == winning_seat:
                trick_state.clear()
                target_play = None
                winning_seat = None
                pass_streak = 0
                cur_seat = PARTNER_MAP[cur_seat]
                if cur_seat in finished_set:
                    break
            else:
                cur_seat = NEXT_SEAT_MAP[cur_seat]

        if is_over():
            break

        if cur_seat == winning_seat:
            # All active opponents passed -> winning_seat leads new trick
            trick_state.clear()
            target_play = None
            winning_seat = None
            pass_streak = 0

        is_leading = target_play is None
        req = {
            "round": round_no,
            "stage": stage,
            "game_no": game_no,
            "seq": seq,
            "seat": cur_seat,
            "hand": list(hands[cur_seat]),
            "current_trick": _trick_view_for_seat(cur_seat, trick_state),
            "finished": list(finished),
            "level": "2",
        }

        t0 = time.perf_counter()
        resp = agents[cur_seat].act(req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > max_act_ms:
            max_act_ms = elapsed_ms

        action = resp.get("action")
        played_ev: EvaluatedPlay | None = None
        if action == "pass":
            if is_leading:
                violations[team_of(cur_seat)] += 1
                min_card = sort_cards_asc(hands[cur_seat])[0]
                played_ev = evaluate_play([min_card], None, hand=hands[cur_seat])
            else:
                played_ev = None
        elif action == "play":
            try:
                ev = evaluate_play(
                    resp.get("cards", []),
                    resp.get("wildcard"),
                    hand=hands[cur_seat],
                    enforce_straight_order=True,
                )
                if not can_beat(ev, target_play):
                    raise RuleViolation("CANNOT_BEAT")
                played_ev = ev
            except RuleViolation:
                violations[team_of(cur_seat)] += 1
                if is_leading:
                    min_card = sort_cards_asc(hands[cur_seat])[0]
                    played_ev = evaluate_play([min_card], None, hand=hands[cur_seat])
                else:
                    played_ev = None
        else:
            violations[team_of(cur_seat)] += 1
            if is_leading:
                min_card = sort_cards_asc(hands[cur_seat])[0]
                played_ev = evaluate_play([min_card], None, hand=hands[cur_seat])

        if played_ev is None:
            trick_state[cur_seat] = {
                "seat": cur_seat,
                "action": "pass",
                "cards": None,
                "card_type": None,
            }
            pass_streak += 1
        else:
            # Deduct cards from hand
            h_cnt = Counter(hands[cur_seat])
            for c in played_ev.cards:
                h_cnt[c] -= 1
            new_hand = []
            for c, cnt in h_cnt.items():
                if cnt > 0:
                    new_hand.extend([c] * cnt)
            hands[cur_seat] = sort_hand(new_hand)

            trick_state[cur_seat] = {
                "seat": cur_seat,
                "action": "play",
                "cards": list(played_ev.cards),
                "card_type": played_ev.card_type,
                "wildcard": dict(played_ev.wildcard),
            }
            target_play = played_ev
            winning_seat = cur_seat
            pass_streak = 0

            if not hands[cur_seat]:
                finished.append({"seat": cur_seat, "rank": len(finished) + 1})
                finished_set.add(cur_seat)

        seq += 1
        cur_seat = NEXT_SEAT_MAP[cur_seat]

    # Compute exact tournament scores
    sn_score, we_score = 0, 0
    if finished:
        first_team = team_of(finished[0]["seat"])
        if len(finished) >= 2 and team_of(finished[1]["seat"]) == first_team:
            pts = 3
        elif len(finished) >= 3 and team_of(finished[2]["seat"]) == first_team:
            pts = 2
        else:
            pts = 1
        if first_team == "SN":
            sn_score = pts
        else:
            we_score = pts

    return {
        "sn_score": sn_score,
        "we_score": we_score,
        "seq": seq - 1,
        "violations": violations,
        "max_act_ms": max_act_ms,
        "finished": finished,
    }


def run_series(num_games: int = 20, enable_pimc: bool = True, seed_base: int = 2026) -> dict:
    """Run a series with 50/50 seat swap matching Round 1/2 rules."""
    half = num_games // 2
    our_total = 0
    opp_total = 0
    our_violations = 0
    max_ms = 0.0
    wins = 0

    # Two independent AI instances (A and B) vs Baseline
    ai_a = StrategicAgentWrapper(time_budget_sec=0.6, enable_pimc=enable_pimc)
    ai_b = StrategicAgentWrapper(time_budget_sec=0.6, enable_pimc=enable_pimc)
    base_1 = GreedyBaselineAgent()
    base_2 = GreedyBaselineAgent()

    for g in range(1, num_games + 1):
        if g <= half:
            # Games 1..half: AI sits S/N
            agents = {"S": ai_a, "N": ai_b, "E": base_1, "W": base_2}
            res = simulate_single_game(agents, game_no=g, seed=seed_base + g)
            our_pts, opp_pts = res["sn_score"], res["we_score"]
            our_v = res["violations"]["SN"]
        else:
            # Swapped: AI sits W/E
            agents = {"W": ai_a, "E": ai_b, "S": base_1, "N": base_2}
            res = simulate_single_game(agents, game_no=g, seed=seed_base + g)
            our_pts, opp_pts = res["we_score"], res["sn_score"]
            our_v = res["violations"]["WE"]

        our_total += our_pts
        opp_total += opp_pts
        our_violations += our_v
        max_ms = max(max_ms, res["max_act_ms"])
        if our_pts > 0:
            wins += 1

    return {
        "games": num_games,
        "our_total": our_total,
        "opp_total": opp_total,
        "our_wins": wins,
        "win_rate": wins / num_games if num_games else 0.0,
        "our_violations": our_violations,
        "max_act_ms": max_ms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--no-pimc", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary = run_series(num_games=args.games, enable_pimc=not args.no_pimc, seed_base=args.seed)
    dt = time.perf_counter() - t0
    print(f"Series finished in {dt:.2f}s: {summary}")
