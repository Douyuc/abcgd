"""Adapter wrapping Lloomverse/DanKS-Train V3 checkpoints inside our 0-violation engine."""

from __future__ import annotations

import logging
import os
import random
import time
from collections import Counter
from typing import Any

from .cards import POWER_TO_RANK, RANK_POWER, SEATS, WILDCARD_CARD, card_rank, card_suit
from .decomposer import decompose_hand
from .rules import (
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
    EvaluatedPlay,
    evaluate_play,
    generate_legal_moves,
)
from .strategy import (
    PASS_RESPONSE,
    _remaining_after,
    _safe_validate_and_return,
    _sample_determinization,
    _simulate_rollout,
    choose_action,
)
from .tracker import GameState, TrackerRegistry, TrickContext

SEAT_TO_DANKS = {"S": 0, "E": 1, "N": 2, "W": 3}

CARD_TYPE_TO_DANKS_KIND = {
    SINGLE: "Single",
    PAIR: "Pair",
    TRIPLET: "Triple",
    TRIPLET_WITH_PAIR: "TriplePlus",
    STRAIGHT: "Straight",
    TRIPLE_PAIR: "StraightPair",
    STEEL_PLATE: "StraightTriple",
    BOMB: "Bomb",
    STRAIGHT_FLUSH: "StraightFlush",
    FOUR_JOKERS: "FourKings",
}

_SEQ_POS_TO_DANKS_RANK = {
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "T",
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
}


def to_danks_card(card: str) -> str:
    """Convert competition card string (e.g. 'S10') to DanKS card label ('ST')."""
    text = str(card).strip().upper()
    return text.replace("10", "T")


def _power_to_danks_rank(power: int) -> str:
    r = POWER_TO_RANK[int(power)]
    return "T" if r == "10" else r


def play_to_danks_rank(play: EvaluatedPlay) -> str:
    """Extract DanKS canonical rank string from an EvaluatedPlay."""
    ct = play.card_type
    if ct == FOUR_JOKERS:
        return "RJ"
    if ct in (STRAIGHT, STRAIGHT_FLUSH, TRIPLE_PAIR, STEEL_PLATE):
        return _SEQ_POS_TO_DANKS_RANK[int(play.comp_key[0])]
    if ct == BOMB:
        return _power_to_danks_rank(int(play.comp_key[-1]))
    return _power_to_danks_rank(int(play.comp_key[0]))


def _prune_legal_for_danks(
    legal_moves: list[EvaluatedPlay], max_cands: int = 80
) -> list[EvaluatedPlay]:
    """Deduplicate suit-isomorphic combos and cap candidates to bound ranker latency."""
    seen: set[tuple] = set()
    deduped: list[EvaluatedPlay] = []
    for m in legal_moves:
        sig = (
            m.card_type,
            m.comp_key,
            len(m.cards),
            bool(m.wildcard),
            card_suit(m.cards[0]) if m.card_type == STRAIGHT_FLUSH else None,
            tuple(sorted(card_rank(c) for c in m.cards)),
        )
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(m)

    if len(deduped) <= max_cands:
        return deduped

    bombs_and_sf = [m for m in deduped if m.tier >= 2]
    nat_t1 = [m for m in deduped if m.tier == 1 and not m.wildcard]
    wc_t1 = [m for m in deduped if m.tier == 1 and m.wildcard]

    kept = bombs_and_sf + nat_t1
    if len(kept) >= max_cands:
        # Preserve all bombs/SF and trim excessive natural Tier-1 plays if needed
        rem_slots = max(0, max_cands - len(bombs_and_sf))
        nat_t1.sort(key=lambda m: (-len(m.cards), m.comp_key))
        return bombs_and_sf + nat_t1[:rem_slots]

    rem_slots = max_cands - len(kept)
    wc_t1.sort(key=lambda m: (-len(m.cards), m.comp_key))
    return kept + wc_t1[:rem_slots]


def _apply_v3pro_asset_safe_gate(
    hand: list[str],
    state: GameState,
    cand_moves: list[EvaluatedPlay | None],
    mask_vals: list[float],
) -> list[float]:
    """V3Pro Safe Gate: mask dominated wildcard/bomb-breaking Tier-1 plays when safe alternatives exist."""
    out = [float(x) for x in mask_vals]
    active = [i for i in range(min(len(cand_moves), len(out))) if out[i] > 0.0]
    if len(active) <= 1:
        return out

    # Preserve full mask on immediate finish or when an enemy has <= 2 cards left
    if any(cand_moves[i] is not None and len(cand_moves[i].cards) == len(hand) for i in active):
        return out
    min_enemy_rem = min(
        [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
        default=99,
    )
    if min_enemy_rem <= 2:
        return out

    nat_ranks = Counter(card_rank(c) for c in hand if c != WILDCARD_CARD)
    bomb_ranks = {r for r, n in nat_ranks.items() if n >= 4}

    costs: dict[int, tuple[int, int]] = {}
    tasks: dict[int, tuple] = {}
    for i in active:
        m = cand_moves[i]
        if m is None:
            costs[i] = (0, 0)
            tasks[i] = ("PASS", (), 0)
            continue
        wc_cost = sum(1 for c in m.cards if c == WILDCARD_CARD) if m.wildcard else 0
        if m.tier >= 2:
            broken_bombs = 0
        else:
            used_nat = Counter(card_rank(c) for c in m.cards if c != WILDCARD_CARD)
            broken_bombs = sum(1 for r in bomb_ranks if 0 < used_nat[r] < nat_ranks[r])
        costs[i] = (wc_cost, broken_bombs)
        tasks[i] = (m.card_type, m.comp_key, len(m.cards))

    dominated: set[int] = set()
    for i in active:
        m_i = cand_moves[i]
        if m_i is None or m_i.tier >= 2 or costs[i] == (0, 0):
            continue
        for j in active:
            if i == j or tasks[i] != tasks[j]:
                continue
            if costs[j][0] <= costs[i][0] and costs[j][1] <= costs[i][1] and costs[j] != costs[i]:
                dominated.add(i)
                break

    if not dominated:
        return out

    surviving = [i for i in active if i not in dominated]
    if not surviving:
        return out
    for i in dominated:
        out[i] = 0.0
    return out


def _apply_v3pro_equivalent_rules(
    chosen: EvaluatedPlay | None,
    hand: list[str],
    legal_moves: list[EvaluatedPlay],
    ctx: TrickContext,
    state: GameState,
) -> EvaluatedPlay | None:
    """V3Pro Equivalent Rules: swap TriplePlus high wings or oversized follow-bombs when strictly safe."""
    if chosen is None or chosen.wildcard or len(chosen.cards) == len(hand):
        return chosen

    nat_ranks = Counter(card_rank(c) for c in hand if c != WILDCARD_CARD)

    # Rule 1: TriplePlus -> keep exact triplet, swap to smaller non-bomb wing pair if residual hand stays intact
    if chosen.card_type == TRIPLET_WITH_PAIR:
        rc = Counter(card_rank(c) for c in chosen.cards)
        triplet_rank = next((r for r, cnt in rc.items() if cnt == 3), None)
        wing_rank = next((r for r, cnt in rc.items() if cnt == 2), None)
        if triplet_rank and wing_rank:
            chosen_trip_cards = Counter(c for c in chosen.cards if card_rank(c) == triplet_rank)
            chosen_wing_pow = RANK_POWER[wing_rank]
            base_rem_score = decompose_hand(_remaining_after(hand, chosen), max_nodes=35).score

            best_alt: EvaluatedPlay | None = None
            best_key = (chosen_wing_pow, -base_rem_score)
            for m in legal_moves:
                if m.card_type != TRIPLET_WITH_PAIR or m.wildcard:
                    continue
                mrc = Counter(card_rank(c) for c in m.cards)
                if mrc.get(triplet_rank, 0) != 3:
                    continue
                if Counter(c for c in m.cards if card_rank(c) == triplet_rank) != chosen_trip_cards:
                    continue
                m_wing = next((r for r, cnt in mrc.items() if cnt == 2), None)
                if not m_wing or nat_ranks.get(m_wing, 0) >= 4:
                    continue
                m_pow = RANK_POWER[m_wing]
                if m_pow >= chosen_wing_pow:
                    continue
                rem_score = decompose_hand(_remaining_after(hand, m), max_nodes=35).score
                if rem_score >= base_rem_score - 0.5:
                    cand_key = (m_pow, -rem_score)
                    if cand_key < best_key:
                        best_key = cand_key
                        best_alt = m
            if best_alt is not None:
                return best_alt

    # Rule 2: Follow Bomb -> use smallest sufficient non-splitting natural bomb when not 1-turn locking
    if not ctx.is_leading and chosen.card_type == BOMB and len(hand) - len(chosen.cards) > 1:
        min_enemy_rem = min(
            [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
            default=99,
        )
        if min_enemy_rem > 4:
            smaller_bombs = []
            for m in legal_moves:
                if m.card_type != BOMB or m.wildcard or m.comp_key >= chosen.comp_key:
                    continue
                br = card_rank(m.cards[0])
                if len(m.cards) < nat_ranks.get(br, 0):
                    continue  # Never split a bigger bomb
                smaller_bombs.append(m)
            if smaller_bombs:
                smaller_bombs.sort(key=lambda m: (m.tier, m.comp_key))
                return smaller_bombs[0]

    return chosen


def _is_danks_available() -> bool:
    try:
        import DanKS  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


class DanKSPolicyAgent:
    """Per-instance DanKS V3 policy wrapped in competition validation & fallback safety."""

    def __init__(
        self,
        ckpt_path: str,
        device: str = "auto",
        fallback_budget_sec: float = 0.6,
    ) -> None:
        if ckpt_path.startswith("danks:"):
            ckpt_path = ckpt_path[len("danks:") :]
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"DanKS checkpoint not found: {ckpt_path}")

        import torch
        from DanKS.retrieval import StructuralCandidateRanker
        from DanKS.retrieval.context import build_context
        from DanKS.retrieval.models import ActionCandidate
        from DanKS.retrieval.partitioner import FullSearchPartitioner
        from DanKS.training.featurizer import IncrementalHistoryFeaturizer, featurize_topk
        from DanKS.training.model import build_selector_from_checkpoint
        from DanKS.training.schema import TOPK

        self._torch = torch
        self._build_context = build_context
        self._ActionCandidate = ActionCandidate
        self._IncrementalHistoryFeaturizer = IncrementalHistoryFeaturizer
        self._featurize_topk = featurize_topk
        self._TOPK = TOPK

        if device == "auto":
            env_dev = os.environ.get("DANKS_DEVICE", "").strip()
            if env_dev:
                self.device = torch.device(env_dev)
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        exhaustive_thr = int(os.environ.get("DANKS_EXHAUSTIVE_THRESHOLD", "9"))
        beam_width = int(os.environ.get("DANKS_BEAM_WIDTH", "20"))
        max_partitions = int(os.environ.get("DANKS_MAX_PARTITIONS", "4"))
        self.max_cands = int(os.environ.get("DANKS_MAX_CANDS", "80"))
        self.enable_pro = os.environ.get("DANKS_ENABLE_PRO", "1").strip() not in ("0", "false", "False")
        self.enable_pro_pimc = os.environ.get("DANKS_PRO_PIMC", "1").strip() not in ("0", "false", "False")

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected dict checkpoint in {ckpt_path}, got {type(payload).__name__}")
        self.model = build_selector_from_checkpoint(payload, device=self.device).eval()
        partitioner = FullSearchPartitioner(
            exhaustive_top_threshold=exhaustive_thr,
            beam_width=beam_width,
            cache_size=4096,
            use_native=False,
            use_native_all=False,
        )
        self.ranker = StructuralCandidateRanker(
            partitioner=partitioner,
            max_partitions=max_partitions,
            lead_max_partitions=max_partitions,
            follow_max_partitions=max_partitions,
        )
        self.ckpt_path = ckpt_path
        self.model_name = f"danks_v3:{os.path.basename(ckpt_path)}"
        self.fallback_budget_sec = fallback_budget_sec

        self.registry = TrackerRegistry()
        self.logger = logging.getLogger("guandan_ai.danks")
        self._game_histories: dict[tuple, dict[str, Any]] = {}

    def clone_fresh(self) -> DanKSPolicyAgent:
        """Create a seat-isolated agent sharing the read-only model and ranker."""
        clone = object.__new__(DanKSPolicyAgent)
        clone._torch = self._torch
        clone._build_context = self._build_context
        clone._ActionCandidate = self._ActionCandidate
        clone._IncrementalHistoryFeaturizer = self._IncrementalHistoryFeaturizer
        clone._featurize_topk = self._featurize_topk
        clone._TOPK = self._TOPK
        clone.device = self.device
        clone.model = self.model
        clone.ranker = self.ranker
        clone.ckpt_path = self.ckpt_path
        clone.model_name = self.model_name
        clone.fallback_budget_sec = self.fallback_budget_sec
        clone.max_cands = self.max_cands
        clone.enable_pro = self.enable_pro
        clone.enable_pro_pimc = self.enable_pro_pimc
        clone.registry = TrackerRegistry()
        clone.logger = self.logger
        clone._game_histories = {}
        return clone

    def _get_game_hist(self, bucket_key: tuple) -> dict[str, Any]:
        entry = self._game_histories.get(bucket_key)
        if entry is None:
            # Strict rule compliance: keep only the active game, never retain prior games
            self._game_histories.clear()
            enc = self._IncrementalHistoryFeaturizer()
            enc.reset()
            entry = {"history": [], "encoder": enc, "last_seq": -1, "has_trick_lead": False}
            self._game_histories[bucket_key] = entry
        return entry

    def _record_trick_updates(self, req: dict, game_hist: dict[str, Any]) -> None:
        seq = int(req.get("seq", 0))
        if seq != 0 and seq == game_hist["last_seq"]:
            return
        game_hist["last_seq"] = seq

        history = game_hist["history"]
        current_trick = req.get("current_trick") or []
        all_pass = all(e.get("action") != "play" for e in current_trick)
        if all_pass:
            game_hist["has_trick_lead"] = False

        # Append only plays/passes from this trick that aren't placeholders before a turn.
        # Identify entries that actually acted since our previous turn by walking backward
        # up to at most 3 seats (next -> partner -> prev).
        seen_play = False
        for entry in current_trick:
            e_seat = entry.get("seat")
            if e_seat not in SEAT_TO_DANKS:
                continue
            pos = SEAT_TO_DANKS[e_seat]
            action = entry.get("action")
            if action == "play" and entry.get("cards"):
                seen_play = True
                try:
                    ev = evaluate_play(
                        entry["cards"],
                        entry.get("wildcard") or None,
                        hand=None,
                        enforce_straight_order=False,
                    )
                    kind = CARD_TYPE_TO_DANKS_KIND[ev.card_type]
                    rank = play_to_danks_rank(ev)
                    cards = [to_danks_card(c) for c in ev.cards]
                    is_lead = not game_hist["has_trick_lead"]
                    game_hist["has_trick_lead"] = True
                    # Avoid duplicate consecutive entries on the same player+cards at trick rollover
                    if not (
                        history
                        and history[-1]["pos"] == pos
                        and history[-1]["kind"] == kind
                        and history[-1]["cards"] == cards
                    ):
                        history.append(
                            {
                                "pos": pos,
                                "kind": kind,
                                "rank": rank,
                                "cards": cards,
                                "lead": is_lead,
                            }
                        )
                except Exception:
                    pass
            elif seen_play and action == "pass":
                history.append({"pos": pos, "kind": "PASS", "rank": None, "cards": [], "lead": False})

    def act(self, req: dict) -> dict:
        state = self.registry.get_or_create(req)
        ctx = state.update(req)
        hand: list[str] = req.get("hand") or []
        if not hand:
            return PASS_RESPONSE

        game_hist = self._get_game_hist(state.bucket_key)
        self._record_trick_updates(req, game_hist)

        legal_moves = generate_legal_moves(
            hand, target=ctx.target_play, include_wildcard_combos=True
        )
        my_pos = SEAT_TO_DANKS[state.seat]

        # 0. Instant finish if any legal move empties our hand
        for m in legal_moves:
            if len(m.cards) == len(hand):
                game_hist["history"].append(
                    {
                        "pos": my_pos,
                        "kind": CARD_TYPE_TO_DANKS_KIND[m.card_type],
                        "rank": play_to_danks_rank(m),
                        "cards": [to_danks_card(c) for c in m.cards],
                        "lead": bool(ctx.is_leading),
                    }
                )
                return _safe_validate_and_return(m, hand, ctx)

        if not ctx.is_leading and not legal_moves:
            game_hist["history"].append(
                {"pos": my_pos, "kind": "PASS", "rank": None, "cards": [], "lead": False}
            )
            return PASS_RESPONSE

        try:
            pruned_moves = _prune_legal_for_danks(legal_moves, max_cands=self.max_cands)
            norm_hand = [to_danks_card(c) for c in hand]
            action_cands = [
                self._ActionCandidate(
                    index=i,
                    kind=CARD_TYPE_TO_DANKS_KIND[m.card_type],
                    cards=tuple(to_danks_card(c) for c in m.cards),
                    rank=play_to_danks_rank(m),
                )
                for i, m in enumerate(pruned_moves)
            ]
            if not ctx.is_leading:
                action_cands.append(
                    self._ActionCandidate(index=len(pruned_moves), kind="PASS", cards=(), rank=None)
                )

            cur_kind = "Lead"
            cur_rank = None
            cur_size = 0
            last_player = None
            if ctx.target_play is not None:
                cur_kind = CARD_TYPE_TO_DANKS_KIND[ctx.target_play.card_type]
                cur_rank = play_to_danks_rank(ctx.target_play)
                cur_size = len(ctx.target_play.cards)
                if ctx.winning_seat in SEAT_TO_DANKS:
                    last_player = SEAT_TO_DANKS[ctx.winning_seat]

            played_flat = [
                to_danks_card(c)
                for s in ("S", "E", "N", "W")
                for c in state.played_by_seat.get(s, ())
            ]
            rctx = self._build_context(
                {
                    "my_seat": my_pos,
                    "curRank": "2",
                    "public_counts": [state.rem_count[s] for s in ("S", "E", "N", "W")],
                    "current_kind": cur_kind,
                    "current_rank": cur_rank,
                    "current_size": cur_size,
                    "last_player": last_player,
                    "played_cards": played_flat,
                    "history": game_hist["history"],
                    "known_hand_cards": {str(my_pos): norm_hand},
                }
            )

            ranked = self.ranker.rank(norm_hand, action_cands, rctx, top_k=self._TOPK)
            cand_moves: list[EvaluatedPlay | None] = []
            for row in ranked:
                act_c = row.action
                if act_c.kind == "PASS":
                    cand_moves.append(None)
                elif 0 <= act_c.index < len(pruned_moves):
                    cand_moves.append(pruned_moves[act_c.index])
                else:
                    target_cnt = Counter(act_c.cards)
                    matched = next(
                        (
                            m
                            for m in pruned_moves
                            if Counter(to_danks_card(c) for c in m.cards) == target_cnt
                        ),
                        None,
                    )
                    cand_moves.append(matched)

            state_arr, cand_arr, mask_arr = self._featurize_topk(
                norm_hand, rctx, ranked, top_k=self._TOPK
            )
            if self.enable_pro:
                eff_mask_list = _apply_v3pro_asset_safe_gate(
                    hand, state, cand_moves, [float(x) for x in mask_arr]
                )
                for mi, mv in enumerate(eff_mask_list):
                    mask_arr[mi] = mv

            hist_arr = game_hist["encoder"].features(game_hist["history"], my_seat=my_pos)

            torch = self._torch
            st_t = torch.as_tensor(state_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
            ca_t = torch.as_tensor(cand_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
            mk_t = torch.as_tensor(mask_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
            hi_t = torch.as_tensor(hist_arr, dtype=torch.float32, device=self.device).unsqueeze(0)

            with torch.inference_mode():
                logits, _value = self.model(st_t, ca_t, mk_t, hi_t)
                filled = logits.masked_fill(mk_t <= 0, torch.finfo(logits.dtype).min)
                logits_list = filled[0].detach().cpu().tolist()
                slot = int(filled.argmax(dim=1)[0].item())

            # Optional V3Pro hard-time-capped PIMC endgame / Post-#1 verification
            if self.enable_pro and self.enable_pro_pimc and len(hand) <= 10:
                active_slots = [i for i in range(len(cand_moves)) if float(mask_arr[i]) > 0.0]
                if len(active_slots) >= 2:
                    sorted_slots = sorted(active_slots, key=lambda idx: logits_list[idx], reverse=True)
                    top1_l = logits_list[sorted_slots[0]]
                    top2_l = logits_list[sorted_slots[1]]
                    min_enemy = min(
                        [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
                        default=99,
                    )
                    if state.finished_seats or (min_enemy <= 5 and (top1_l - top2_l) < 0.85):
                        top_k_slots = [s for s in sorted_slots[:3] if logits_list[s] >= top1_l - 1.2]
                        if len(top_k_slots) >= 2:
                            our_team = {state.seat, state.partner_seat}
                            init_finished = [
                                f["seat"] for f in req.get("finished", []) if f.get("seat") in SEATS
                            ]
                            rgen = random.Random(int(req.get("seq", 0)) * 131 + int(req.get("game_no", 0)))
                            totals = [0.0] * len(top_k_slots)
                            samples = 0
                            deadline = time.perf_counter() + 0.25
                            while samples < 16 and time.perf_counter() < deadline:
                                det_hands = _sample_determinization(hand, state, rgen)
                                for k_idx, s_idx in enumerate(top_k_slots):
                                    if time.perf_counter() >= deadline:
                                        break
                                    totals[k_idx] += _simulate_rollout(
                                        det_hands,
                                        state.seat,
                                        cand_moves[s_idx],
                                        ctx.target_play,
                                        ctx.winning_seat,
                                        init_finished,
                                        our_team,
                                        rgen,
                                    )
                                samples += 1
                            if samples >= 4:
                                best_k = max(
                                    range(len(top_k_slots)),
                                    key=lambda idx: (totals[idx] / samples) + 0.30 * (logits_list[top_k_slots[idx]] - top1_l),
                                )
                                slot = top_k_slots[best_k]

            chosen: EvaluatedPlay | None = cand_moves[slot] if 0 <= slot < len(cand_moves) else None
            if self.enable_pro and chosen is not None:
                chosen = _apply_v3pro_equivalent_rules(chosen, hand, pruned_moves, ctx, state)

            if chosen is None and ctx.is_leading:
                chosen = pruned_moves[0] if pruned_moves else legal_moves[0]

            if chosen is None:
                game_hist["history"].append(
                    {"pos": my_pos, "kind": "PASS", "rank": None, "cards": [], "lead": False}
                )
            else:
                game_hist["history"].append(
                    {
                        "pos": my_pos,
                        "kind": CARD_TYPE_TO_DANKS_KIND[chosen.card_type],
                        "rank": play_to_danks_rank(chosen),
                        "cards": [to_danks_card(c) for c in chosen.cards],
                        "lead": bool(ctx.is_leading),
                    }
                )
                game_hist["has_trick_lead"] = True

            return _safe_validate_and_return(chosen, hand, ctx)
        except Exception as exc:
            self.logger.warning("DanKSPolicyAgent fallback due to error: %s", exc)
            return choose_action(
                req,
                state,
                ctx,
                time_budget_sec=self.fallback_budget_sec,
                enable_pimc=False,
            )
