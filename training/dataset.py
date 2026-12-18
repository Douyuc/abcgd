"""Dataset extraction from platform match exports (.zip / .json) for imitation learning & offline benchmarks."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from collections import Counter
from typing import Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.cards import NEXT_SEAT_MAP, sort_hand
from guandan_ai.decomposer import decompose_hand
from guandan_ai.features import (
    extract_action_features,
    extract_state_features,
    prune_candidates_for_nn,
)
from guandan_ai.rules import evaluate_play, generate_legal_moves
from guandan_ai.strategy import evaluate_candidates_with_lookahead
from guandan_ai.tracker import TrackerRegistry

DEFAULT_EXPORT_ZIP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "training",
    "data",
    "export_dou_50.zip",
)
DEFAULT_EXPORT_ZIP_2 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "training",
    "data",
    "export_zeng_38.zip",
)
DEFAULT_EXPORT_ZIP_3 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "training",
    "data",
    "export_wang_20.zip",
)
DEFAULT_EXPORT_ZIP_4 = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "training",
    "data",
    "export_huang_20.zip",
)
DEFAULT_EXPORT_ZIPS = [
    DEFAULT_EXPORT_ZIP,
    DEFAULT_EXPORT_ZIP_2,
    DEFAULT_EXPORT_ZIP_3,
    DEFAULT_EXPORT_ZIP_4,
]


def load_games_from_exports(paths: Iterable[str]) -> list[dict]:
    """Load deduplicated game dictionaries from one or more platform export .zip or matches.json files."""
    games: list[dict] = []
    seen_ids: set[str] = set()

    def _append_unique(items: Iterable[dict]) -> None:
        for g in items:
            gid = g.get("gameId")
            if gid is not None:
                key = str(gid)
                if key in seen_ids:
                    continue
                seen_ids.add(key)
            games.append(g)

    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Export file not found: {p}")
        if p.endswith(".zip"):
            with zipfile.ZipFile(p) as zf:
                mnames = [n for n in zf.namelist() if n.endswith("matches.json")]
                if not mnames:
                    raise ValueError(f"No matches.json found in {p}")
                data = json.loads(zf.read(mnames[0]).decode("utf-8"))
        else:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)

        if isinstance(data, dict) and "matches" in data:
            for m in data["matches"]:
                _append_unique(m.get("games", []))
        elif isinstance(data, dict) and "games" in data:
            _append_unique(data["games"])
        elif isinstance(data, list):
            _append_unique(data)
    return games


def extract_unique_deals(games: list[dict]) -> list[dict]:
    """Extract deduplicated deals (seed + 4 initialHands) from platform games."""
    seen: set[tuple] = set()
    deals: list[dict] = []
    for g in games:
        ih = g.get("initialHands")
        if not ih or len(ih) != 4:
            continue
        sig = (g.get("seed"), tuple(ih.get("S", ())))
        if sig in seen:
            continue
        seen.add(sig)
        deals.append(
            {
                "gameId": g.get("gameId"),
                "seed": g.get("seed"),
                "initialHands": {s: list(ih[s]) for s in ("S", "E", "N", "W")},
            }
        )
    return deals


def extract_baseline_imitation_samples(
    games: list[dict], max_cands: int = 28
) -> list[dict]:
    """Replay games and extract all non-trivial Platform Baseline AI decision samples."""
    samples: list[dict] = []

    for gi, g in enumerate(games):
        my_seats = set(g.get("mySeats", ()))
        ih = g.get("initialHands")
        if not ih:
            continue
        hands = {s: list(cards) for s, cards in ih.items()}
        finished: list[dict] = []
        finished_set: set[str] = set()
        trick_state: dict[str, dict] = {}
        winning_seat: str | None = None
        target_play = None
        pass_streak = 0
        regs = {s: TrackerRegistry() for s in ("S", "E", "N", "W")}
        seed_val = g.get("seed", gi)

        for st in g.get("steps", []):
            seat = st["seat"]
            action = (st.get("action") or "").upper()
            if action == "CHECK":
                continue

            # Reset trick state on new lead or 接风
            is_lead = target_play is None
            if not is_lead:
                if seat == winning_seat:
                    is_lead = True
                elif winning_seat in finished_set:
                    active_others = sum(
                        1
                        for s in ("S", "E", "N", "W")
                        if s != winning_seat and s not in finished_set
                    )
                    if pass_streak >= active_others:
                        is_lead = True
            if is_lead:
                trick_state.clear()
                target_play = None
                winning_seat = None
                pass_streak = 0

            order = []
            cur = NEXT_SEAT_MAP[seat]
            for _ in range(3):
                e = trick_state.get(cur)
                order.append(
                    e
                    if e is not None
                    else {"seat": cur, "action": "pass", "cards": None, "card_type": None}
                )
                cur = NEXT_SEAT_MAP[cur]

            req = {
                "round": 1,
                "stage": "EXPORT",
                "game_no": gi + 1,
                "seq": int(st["seq"]),
                "seat": seat,
                "hand": list(hands[seat]),
                "current_trick": order,
                "finished": list(finished),
                "level": "2",
            }
            state = regs[seat].get_or_create(req)
            ctx = state.update(req)

            # Collect samples for Platform Baseline seats (mine == False)
            if seat not in my_seats:
                legal_moves = generate_legal_moves(
                    hands[seat], target=ctx.target_play, include_wildcard_combos=True
                )
                plan_before = decompose_hand(hands[seat], max_nodes=80)
                eval_nn = prune_candidates_for_nn(
                    legal_moves, plan_before, max_cands=max_cands
                )
                cand_moves = list(eval_nn) if ctx.is_leading else [None] + list(eval_nn)

                # Locate ground-truth Baseline action
                target_idx = -1
                if action == "PASS":
                    if not ctx.is_leading:
                        target_idx = 0
                elif action == "PLAY":
                    gt_ev = evaluate_play(
                        st["cards"],
                        st.get("wildcard") or None,
                        hand=hands[seat],
                        enforce_straight_order=False,
                    )
                    gt_cnt = Counter(gt_ev.cards)
                    for idx, m in enumerate(cand_moves):
                        if (
                            m is not None
                            and m.card_type == gt_ev.card_type
                            and m.comp_key == gt_ev.comp_key
                            and Counter(m.cards) == gt_cnt
                        ):
                            target_idx = idx
                            break
                    if target_idx < 0:
                        for idx, m in enumerate(cand_moves):
                            if (
                                m is not None
                                and m.card_type == gt_ev.card_type
                                and m.comp_key == gt_ev.comp_key
                                and len(m.cards) == len(gt_ev.cards)
                            ):
                                target_idx = idx
                                break
                    if target_idx < 0:
                        # Inject exact ground-truth move if pruned out
                        cand_moves.append(gt_ev)
                        target_idx = len(cand_moves) - 1

                if target_idx >= 0 and len(cand_moves) > 1:
                    heur_scores, plan_afters = evaluate_candidates_with_lookahead(
                        hands[seat], plan_before, state, ctx, cand_moves, max_nodes=25
                    )
                    best_heur = max(heur_scores) if heur_scores else 0.0
                    sorted_h_idx = sorted(
                        range(len(heur_scores)), key=lambda i: heur_scores[i], reverse=True
                    )
                    heur_ranks = [0] * len(heur_scores)
                    for r_i, idx_i in enumerate(sorted_h_idx):
                        heur_ranks[idx_i] = r_i

                    s_vec, s_cache = extract_state_features(
                        hands[seat],
                        plan_before,
                        state,
                        ctx,
                        legal_moves,
                        seq=int(st["seq"]),
                    )
                    a_vecs = [
                        extract_action_features(
                            m,
                            hands[seat],
                            plan_before,
                            state,
                            ctx,
                            s_cache,
                            plan_after=pa,
                            heur_score=hs,
                            best_heur_score=best_heur,
                            heur_rank=hr,
                        )
                        for m, pa, hs, hr in zip(cand_moves, plan_afters, heur_scores, heur_ranks)
                    ]
                    samples.append(
                        {
                            "seed": seed_val,
                            "game_id": g.get("gameId"),
                            "seq": int(st["seq"]),
                            "is_leading": ctx.is_leading,
                            "is_pass": (action == "PASS"),
                            "state_vec": s_vec,
                            "action_vecs": a_vecs,
                            "target_idx": target_idx,
                        }
                    )

            # Apply ground-truth action to advance table state
            if action == "PLAY":
                cards = st["cards"]
                wc = st.get("wildcard") or {}
                ev = evaluate_play(
                    cards, wc if wc else None, hand=hands[seat], enforce_straight_order=False
                )
                hc = Counter(hands[seat])
                for c in cards:
                    hc[c] -= 1
                hands[seat] = sort_hand(
                    [c for c, cnt in hc.items() for _ in range(cnt) if cnt > 0]
                )
                trick_state[seat] = {
                    "seat": seat,
                    "action": "play",
                    "cards": list(cards),
                    "card_type": ev.card_type,
                    "wildcard": dict(ev.wildcard),
                }
                target_play = ev
                winning_seat = seat
                pass_streak = 0
                if not hands[seat]:
                    finished.append({"seat": seat, "rank": len(finished) + 1})
                    finished_set.add(seat)
            elif action == "PASS":
                trick_state[seat] = {
                    "seat": seat,
                    "action": "pass",
                    "cards": None,
                    "card_type": None,
                }
                pass_streak += 1

    return samples


def split_by_seed(samples: list[dict], val_ratio: float = 0.2) -> tuple[list[dict], list[dict]]:
    """Split samples into train and val strictly grouped by deal seed to prevent leakage."""
    seeds = sorted({s["seed"] for s in samples}, key=str)
    step = max(2, int(round(1.0 / val_ratio)))
    val_seeds = {sd for idx, sd in enumerate(seeds) if idx % step == 0}
    train = [s for s in samples if s["seed"] not in val_seeds]
    val = [s for s in samples if s["seed"] in val_seeds]
    return train, val


def split_kfold_by_seed(
    samples: list[dict], k: int = 5
) -> list[tuple[list[dict], list[dict]]]:
    """Create k deterministic (train, val) folds strictly grouped by deal seed."""
    seeds = sorted({s["seed"] for s in samples}, key=str)
    folds: list[tuple[list[dict], list[dict]]] = []
    for f_idx in range(k):
        val_seeds = {sd for i, sd in enumerate(seeds) if i % k == f_idx}
        tr = [s for s in samples if s["seed"] not in val_seeds]
        va = [s for s in samples if s["seed"] in val_seeds]
        folds.append((tr, va))
    return folds
