#!/usr/bin/env python3
"""Compact 0-token local audit of recent platform games for quick Agent review."""

from __future__ import annotations

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.cards import NEXT_SEAT_MAP
from guandan_ai.rules import evaluate_play
from training.dataset import load_games_from_exports


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _safe_eval(cards: list[str], wildcard: dict | None, hand: list[str]):
    if not cards:
        return None
    try:
        return evaluate_play(cards, wildcard or None, hand=hand, enforce_straight_order=False)
    except Exception:
        return None


def audit_games(games: list[dict], max_moments: int = 5) -> str:
    if not games:
        return "No games found."

    us_pts = 0
    op_pts = 0
    head_wins = 0
    us_double = 0
    op_double = 0
    sn_us = sn_op = we_us = we_op = 0

    our_total = our_pass = 0
    vs_enemy_total = vs_enemy_pass = 0
    vs_partner_total = vs_partner_pass = 0
    mid_bombs = 0
    violations = 0
    latencies: list[float] = []
    critical_moments: list[tuple[int, str]] = []

    for gi, g in enumerate(games, 1):
        my_seats = set(g.get("mySeats", ()))
        is_sn = my_seats == {"S", "N"}

        # Score, rank, and violations from platform schema
        res = g.get("result") or {}
        ranks = sorted(g.get("ranks") or [], key=lambda r: r.get("rank", 99))
        fo = [r["seat"] for r in ranks if "seat" in r]
        my_sc = res.get("myPoints")
        op_sc = res.get("opponentPoints")
        if my_sc is None or op_sc is None:
            my_sc, op_sc = 0, 0

        for sc_entry in g.get("scores") or []:
            if sc_entry.get("mine"):
                violations += int(sc_entry.get("violations", 0)) + int(sc_entry.get("timeouts", 0))

        us_pts += int(my_sc)
        op_pts += int(op_sc)
        if is_sn:
            sn_us += int(my_sc)
            sn_op += int(op_sc)
        else:
            we_us += int(my_sc)
            we_op += int(op_sc)

        first_seat = fo[0] if fo else None
        if first_seat in my_seats:
            head_wins += 1
        if my_sc == 3:
            us_double += 1
        if op_sc == 3:
            op_double += 1

        ih = g.get("initialHands") or {}
        hands = {s: list(cards) for s, cards in ih.items()}
        finished_set: set[str] = set()
        winning_seat: str | None = None
        target_play = None
        pass_streak = 0
        first_finisher: str | None = None
        game_id = g.get("gameId", f"G{gi}")

        for step_idx, st in enumerate(g.get("steps", [])):
            seat = st.get("seat")
            action = (st.get("action") or "").upper()
            if action == "CHECK" or seat not in hands:
                continue

            # Reset trick state
            is_lead = target_play is None
            if not is_lead:
                if seat == winning_seat:
                    is_lead = True
                elif winning_seat in finished_set:
                    active_others = sum(
                        1 for s in ("S", "E", "N", "W") if s != winning_seat and s not in finished_set
                    )
                    if pass_streak >= active_others:
                        is_lead = True
            if is_lead:
                target_play = None
                winning_seat = None
                pass_streak = 0

            cards = st.get("cards") or []
            if seat in my_seats:
                our_total += 1
                lat = st.get("durationMs") or st.get("latencyMs") or st.get("elapsedMs")
                if isinstance(lat, (int, float)):
                    latencies.append(float(lat))
                if st.get("isFallback") or st.get("violation") or st.get("error"):
                    violations += 1

                if not is_lead:
                    vs_enemy = winning_seat not in my_seats
                    if vs_enemy:
                        vs_enemy_total += 1
                    else:
                        vs_partner_total += 1

                if action == "PASS":
                    our_pass += 1
                    if not is_lead:
                        if winning_seat not in my_seats:
                            vs_enemy_pass += 1
                        else:
                            vs_partner_pass += 1

                    # Record critical head-loss moment: passing vs enemy when enemy <= 6 cards & no one finished yet
                    if (
                        first_finisher is None
                        and first_seat is not None
                        and first_seat not in my_seats
                        and winning_seat is not None
                        and winning_seat not in my_seats
                        and len(hands[winning_seat]) <= 6
                    ):
                        my_n = len(hands[seat])
                        en_n = len(hands[winning_seat])
                        tp_str = f"{target_play.card_type}({','.join(target_play.cards)})" if target_play else "?"
                        priority = (10 - en_n) * 10 + (1 if winning_seat == first_seat else 0) * 20
                        critical_moments.append(
                            (
                                priority,
                                f"  - G#{gi}({game_id}) t{step_idx}: {seat}({my_n}c) PASS vs {winning_seat}({en_n}c) {tp_str} -> {first_seat} won #1 ({my_sc}:{op_sc})",
                            )
                        )
                else:
                    ev = _safe_eval(cards, st.get("wildcard"), hands[seat])
                    if ev and ev.card_type in ("BOMB", "STRAIGHT_FLUSH", "FOUR_JOKERS") and len(hands[seat]) > 7:
                        mid_bombs += 1

            # Apply play
            if action == "PASS":
                pass_streak += 1
            else:
                ev = _safe_eval(cards, st.get("wildcard"), hands[seat])
                for c in cards:
                    if c in hands[seat]:
                        hands[seat].remove(c)
                if len(hands[seat]) == 0:
                    finished_set.add(seat)
                    if first_finisher is None:
                        first_finisher = seat
                target_play = ev
                winning_seat = seat
                pass_streak = 0

    n = len(games)
    lines = [
        f"=== Audit Summary ({n} games) ===",
        f"Score: US {us_pts} : {op_pts} OP | Head-Win(#1): {head_wins}/{n} ({head_wins/n*100:.0f}%) | 3:0={us_double}, 0:3={op_double}",
        f"Seats: SN={sn_us}:{sn_op} | WE={we_us}:{we_op}",
        (
            f"Pass: overall={our_pass}/{our_total} ({(our_pass/our_total*100) if our_total else 0:.1f}%) | "
            f"vsEnemy={vs_enemy_pass}/{vs_enemy_total} ({(vs_enemy_pass/vs_enemy_total*100) if vs_enemy_total else 0:.1f}%) | "
            f"vsPartner={vs_partner_pass}/{vs_partner_total} ({(vs_partner_pass/vs_partner_total*100) if vs_partner_total else 0:.1f}%)"
        ),
        (
            f"Mid-Game Bombs(>7c): {mid_bombs} | Violations/Fallbacks: {violations} | "
            f"Latency(ms): p50={_percentile(latencies,50):.0f} p95={_percentile(latencies,95):.0f} max={max(latencies) if latencies else 0:.0f}"
        ),
    ]

    if critical_moments:
        critical_moments.sort(key=lambda x: x[0], reverse=True)
        lines.append(f"Top {min(max_moments, len(critical_moments))} Critical Head-Loss Passes (enemy <=6c before #1):")
        for _, msg in critical_moments[:max_moments]:
            lines.append(msg)
    else:
        lines.append("Critical Head-Loss Passes: none detected.")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit recent Guandan platform export games.")
    parser.add_argument("export_path", help="Path to platform export .zip or matches.json")
    parser.add_argument("--last", type=int, default=10, help="Audit last N games (0 = all, default 10)")
    parser.add_argument("--moments", type=int, default=5, help="Max critical moments to print")
    args = parser.parse_args()

    games = load_games_from_exports([args.export_path])
    if args.last > 0:
        games = games[-args.last :]
    print(audit_games(games, max_moments=args.moments))


if __name__ == "__main__":
    main()
