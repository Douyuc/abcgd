#!/usr/bin/env python3
"""Fixed-Level-2 Online PPO Fine-Tuning for DanKS V3 (RTX 4070 Ti SUPER + CPU Self-Play).

Runs mirrored self-play inside our exact competition simulator (fixed level='2',
no tribute, ascending straights, suit-ranked straight flushes) and batches PPO +
Value + KL-anchor gradient updates on a single GPU.

Example (Windows PowerShell, ~30-60 min):
    python -u training/finetune_danks_v3.py --init-checkpoint checkpoints\top10_selector_v3_online.pt --iters 30 --deals-per-iter 120 --eval-deals 60 --workers 6
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.cards import NEXT_SEAT_MAP, sort_hand
from guandan_ai.danks_adapter import (
    CARD_TYPE_TO_DANKS_KIND,
    SEAT_TO_DANKS,
    DanKSPolicyAgent,
    _prune_legal_for_danks,
    play_to_danks_rank,
    to_danks_card,
)
from guandan_ai.rules import EvaluatedPlay, evaluate_play, generate_legal_moves
from guandan_ai.strategy import PASS_RESPONSE, _safe_validate_and_return
from guandan_ai.tracker import TrackerRegistry
from scripts.simulate_match import simulate_single_game
from training.dataset import load_games_from_exports
from training.eval_arena import evaluate_matchup, make_random_deals


def _shaped_score(my_pts: int, opp_pts: int) -> float:
    """Amplify 3:0 double-ups (+1.25) and penalize 0:3 double-downs (-1.25)."""
    if my_pts == 3:
        return 1.25
    if my_pts == 2:
        return 0.75
    if my_pts == 1:
        return 0.25
    if opp_pts == 1:
        return -0.25
    if opp_pts == 2:
        return -0.75
    if opp_pts == 3:
        return -1.25
    return (my_pts - opp_pts) / 3.0


class RecordingDanKSAgent(DanKSPolicyAgent):
    """CPU-worker DanKS V3 agent recording PPO rollout transitions with Boltzmann exploration."""

    def __init__(
        self,
        ckpt_path: str,
        temperature: float = 0.65,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(ckpt_path=ckpt_path, device="cpu")
        self.temperature = temperature
        self.rng = rng or random.Random()
        self.enable_pro = False
        self.enable_pro_pimc = False
        self.trajectory: list[tuple] = []

    def clone_recorder(self, temperature: float, rng: random.Random) -> RecordingDanKSAgent:
        clone = self.clone_fresh()
        clone.__class__ = RecordingDanKSAgent
        clone.temperature = temperature
        clone.rng = rng
        clone.enable_pro = False
        clone.enable_pro_pimc = False
        clone.trajectory = []
        return clone  # type: ignore[return-value]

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

        from guandan_ai.danks_adapter import _prune_legal_for_danks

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
        state_arr, cand_arr, mask_arr = self._featurize_topk(
            norm_hand, rctx, ranked, top_k=self._TOPK
        )
        hist_arr = game_hist["encoder"].features(game_hist["history"], my_seat=my_pos)

        torch_mod = self._torch
        st_t = torch_mod.as_tensor(state_arr, dtype=torch_mod.float32, device=self.device).unsqueeze(0)
        ca_t = torch_mod.as_tensor(cand_arr, dtype=torch_mod.float32, device=self.device).unsqueeze(0)
        mk_t = torch_mod.as_tensor(mask_arr, dtype=torch_mod.float32, device=self.device).unsqueeze(0)
        hi_t = torch_mod.as_tensor(hist_arr, dtype=torch_mod.float32, device=self.device).unsqueeze(0)

        with torch_mod.inference_mode():
            logits, value = self.model(st_t, ca_t, mk_t, hi_t)
            t = max(0.15, float(self.temperature))
            scaled = (logits / t).masked_fill(mk_t <= 0, -1e9)
            probs = torch_mod.softmax(scaled, dim=1)[0].cpu().tolist()
            log_probs = torch_mod.log_softmax(scaled, dim=1)[0].cpu().tolist()
            val_est = float(value.reshape(-1)[0].item())

        active = [i for i in range(len(ranked)) if float(mask_arr[i]) > 0.0]
        if len(active) >= 2:
            pick = self.rng.random() * sum(probs[i] for i in active)
            acc = 0.0
            slot = active[0]
            for i in active:
                acc += probs[i]
                if acc >= pick:
                    slot = i
                    break
            old_lp = float(log_probs[slot])
            is_post1 = bool(req.get("finished"))
            self.trajectory.append(
                (
                    np.asarray(state_arr, dtype=np.float32),
                    np.asarray(cand_arr, dtype=np.float32),
                    np.asarray(mask_arr, dtype=np.float32),
                    np.asarray(hist_arr, dtype=np.float32),
                    int(slot),
                    old_lp,
                    val_est,
                    is_post1,
                )
            )
        else:
            slot = active[0] if active else 0

        selected = ranked[slot].action
        chosen: EvaluatedPlay | None = None
        if selected.kind != "PASS":
            if 0 <= selected.index < len(pruned_moves):
                chosen = pruned_moves[selected.index]
            else:
                target_cnt = Counter(selected.cards)
                for m in pruned_moves:
                    if Counter(to_danks_card(c) for c in m.cards) == target_cnt:
                        chosen = m
                        break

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


_WORKER_MODEL_CACHE: dict[str, RecordingDanKSAgent] = {}


def _get_worker_agent(path: str, temp: float, rng: random.Random) -> RecordingDanKSAgent:
    base = _WORKER_MODEL_CACHE.get(path)
    if base is None:
        base = RecordingDanKSAgent(ckpt_path=path, temperature=temp, rng=rng)
        _WORKER_MODEL_CACHE[path] = base
    return base.clone_recorder(temperature=temp, rng=rng)


def _worker_danks_pair(task: tuple) -> dict:
    """Windows spawn-safe worker running 1 mirrored deal (2 games) on CPU."""
    deal_idx, deal, policy_path, opp_path, sample_temp, seed_offset, post1_weight, we_weight = task
    rng = random.Random(seed_offset + deal_idx * 97)
    ih = deal["initialHands"]
    seed = int(deal.get("seed") or (50000 + deal_idx))

    # Game 1: Policy sits SN, Opponent sits WE (greedy eval for opponent)
    rec_s1 = _get_worker_agent(policy_path, sample_temp, rng)
    rec_n1 = _get_worker_agent(policy_path, sample_temp, rng)
    opp_e1 = _get_worker_agent(opp_path, 0.15, rng)
    opp_w1 = _get_worker_agent(opp_path, 0.15, rng)
    opp_e1.temperature = 0.0
    opp_w1.temperature = 0.0
    # Use deterministic greedy selection for opponent by toggling act mode
    opp_e1_base = DanKSPolicyAgent(opp_path, device="cpu") if opp_path not in _WORKER_MODEL_CACHE else _WORKER_MODEL_CACHE[opp_path].clone_fresh()
    opp_w1_base = opp_e1_base.clone_fresh()
    opp_e1_base.enable_pro = False
    opp_w1_base.enable_pro = False

    r1 = simulate_single_game(
        {"S": rec_s1, "N": rec_n1, "E": opp_e1_base, "W": opp_w1_base},
        game_no=deal_idx * 2 + 1,
        seed=seed,
        initial_hands=ih,
    )
    sn1, we1 = r1["sn_score"], r1["we_score"]

    # Game 2 (mirrored): Policy sits WE, Opponent sits SN
    rec_e2 = _get_worker_agent(policy_path, sample_temp, rng)
    rec_w2 = _get_worker_agent(policy_path, sample_temp, rng)
    opp_s2 = opp_e1_base.clone_fresh()
    opp_n2 = opp_e1_base.clone_fresh()
    opp_s2.enable_pro = False
    opp_n2.enable_pro = False

    r2 = simulate_single_game(
        {"S": opp_s2, "N": opp_n2, "E": rec_e2, "W": rec_w2},
        game_no=deal_idx * 2 + 2,
        seed=seed,
        initial_hands=ih,
    )
    sn2, we2 = r2["sn_score"], r2["we_score"]

    raw_r1 = _shaped_score(sn1, we1)
    raw_r2 = _shaped_score(we2, sn2)
    deal_adv = 0.5 * (raw_r1 + raw_r2)

    adv1 = 0.75 * deal_adv + 0.25 * raw_r1
    adv2 = 0.75 * deal_adv + 0.25 * raw_r2

    transitions = []
    for st, ca, mk, hi, slot, lp, val_est, is_post1 in rec_s1.trajectory + rec_n1.trajectory:
        w = post1_weight if is_post1 else 1.0
        transitions.append((st, ca, mk, hi, slot, lp, adv1, raw_r1, w))
    for st, ca, mk, hi, slot, lp, val_est, is_post1 in rec_e2.trajectory + rec_w2.trajectory:
        w = (post1_weight if is_post1 else 1.0) * we_weight
        transitions.append((st, ca, mk, hi, slot, lp, adv2, raw_r2, w))

    return {
        "pol_pts": sn1 + we2,
        "opp_pts": we1 + sn2,
        "pol_wins": (1 if sn1 > 0 else 0) + (1 if we2 > 0 else 0),
        "violations": r1["violations"]["SN"] + r2["violations"]["WE"],
        "transitions": transitions,
    }


def _save_danks_checkpoint(base_payload: dict, model: torch.nn.Module, out_path: str) -> None:
    payload = copy.deepcopy(base_payload)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)


def _extract_danks_bc_samples(
    export_paths: list[str],
    bc_seats: str = "we",
    max_cands: int = 80,
) -> list[tuple]:
    """Replay platform exports and extract DanKS-format BC samples from Platform Baseline seats."""
    from DanKS.retrieval import StructuralCandidateRanker
    from DanKS.retrieval.context import build_context
    from DanKS.retrieval.models import ActionCandidate
    from DanKS.retrieval.partitioner import FullSearchPartitioner
    from DanKS.training.featurizer import IncrementalHistoryFeaturizer, featurize_topk
    from DanKS.training.schema import TOPK

    games = load_games_from_exports(export_paths)
    if not games:
        return []

    partitioner = FullSearchPartitioner(
        exhaustive_top_threshold=9,
        beam_width=20,
        cache_size=4096,
        use_native=False,
        use_native_all=False,
    )
    ranker = StructuralCandidateRanker(
        partitioner=partitioner,
        max_partitions=4,
        lead_max_partitions=4,
        follow_max_partitions=4,
    )
    target_seats = {"W", "E"} if bc_seats == "we" else {"S", "E", "N", "W"}
    samples: list[tuple] = []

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
        danks_history: list[dict] = []
        enc = IncrementalHistoryFeaturizer()
        enc.reset()

        for st in g.get("steps", []):
            seat = st.get("seat")
            action = (st.get("action") or "").upper()
            if action == "CHECK" or seat not in hands:
                continue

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
                "seq": int(st.get("seq", 0)),
                "seat": seat,
                "hand": list(hands[seat]),
                "current_trick": order,
                "finished": list(finished),
                "level": "2",
            }
            state = regs[seat].get_or_create(req)
            ctx = state.update(req)
            my_pos = SEAT_TO_DANKS[seat]

            # Extract BC sample if this is a Platform Baseline seat matching target_seats (e.g. WE)
            if seat not in my_seats and seat in target_seats and hands[seat]:
                legal_moves = generate_legal_moves(
                    hands[seat], target=ctx.target_play, include_wildcard_combos=True
                )
                if legal_moves or not ctx.is_leading:
                    pruned_moves = _prune_legal_for_danks(legal_moves, max_cands=max_cands)
                    norm_hand = [to_danks_card(c) for c in hands[seat]]
                    action_cands = [
                        ActionCandidate(
                            index=i,
                            kind=CARD_TYPE_TO_DANKS_KIND[m.card_type],
                            cards=tuple(to_danks_card(c) for c in m.cards),
                            rank=play_to_danks_rank(m),
                        )
                        for i, m in enumerate(pruned_moves)
                    ]
                    if not ctx.is_leading:
                        action_cands.append(
                            ActionCandidate(index=len(pruned_moves), kind="PASS", cards=(), rank=None)
                        )

                    if len(action_cands) >= 2:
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
                        rctx = build_context(
                            {
                                "my_seat": my_pos,
                                "curRank": "2",
                                "public_counts": [len(hands[s]) for s in ("S", "E", "N", "W")],
                                "current_kind": cur_kind,
                                "current_rank": cur_rank,
                                "current_size": cur_size,
                                "last_player": last_player,
                                "played_cards": played_flat,
                                "history": danks_history,
                                "known_hand_cards": {str(my_pos): norm_hand},
                            }
                        )
                        try:
                            ranked = ranker.rank(norm_hand, action_cands, rctx, top_k=TOPK)
                            state_arr, cand_arr, mask_arr = featurize_topk(
                                norm_hand, rctx, ranked, top_k=TOPK
                            )
                            hist_arr = enc.features(danks_history, my_seat=my_pos)

                            target_slot = -1
                            if action == "PASS":
                                for slot_i, row in enumerate(ranked):
                                    if float(mask_arr[slot_i]) > 0.0 and row.action.kind == "PASS":
                                        target_slot = slot_i
                                        break
                            elif action == "PLAY":
                                gt_ev = evaluate_play(
                                    st["cards"],
                                    st.get("wildcard") or None,
                                    hand=hands[seat],
                                    enforce_straight_order=False,
                                )
                                gt_kind = CARD_TYPE_TO_DANKS_KIND[gt_ev.card_type]
                                gt_rank = play_to_danks_rank(gt_ev)
                                gt_cnt = Counter(to_danks_card(c) for c in gt_ev.cards)
                                for slot_i, row in enumerate(ranked):
                                    if float(mask_arr[slot_i]) <= 0.0:
                                        continue
                                    if row.action.kind == gt_kind and Counter(row.action.cards) == gt_cnt:
                                        target_slot = slot_i
                                        break
                                if target_slot < 0:
                                    for slot_i, row in enumerate(ranked):
                                        if float(mask_arr[slot_i]) <= 0.0:
                                            continue
                                        if (
                                            row.action.kind == gt_kind
                                            and row.action.rank == gt_rank
                                            and len(row.action.cards) == len(gt_ev.cards)
                                        ):
                                            target_slot = slot_i
                                            break

                            active_cnt = sum(1 for x in mask_arr if float(x) > 0.0)
                            if target_slot >= 0 and active_cnt >= 2:
                                samples.append(
                                    (
                                        np.asarray(state_arr, dtype=np.float32),
                                        np.asarray(cand_arr, dtype=np.float32),
                                        np.asarray(mask_arr, dtype=np.float32),
                                        np.asarray(hist_arr, dtype=np.float32),
                                        int(target_slot),
                                        1.5 if bool(finished) else 1.0,
                                    )
                                )
                        except Exception:
                            pass

            # Advance ground-truth table state & DanKS history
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
                danks_history.append(
                    {
                        "pos": my_pos,
                        "kind": CARD_TYPE_TO_DANKS_KIND[ev.card_type],
                        "rank": play_to_danks_rank(ev),
                        "cards": [to_danks_card(c) for c in ev.cards],
                        "lead": bool(is_lead),
                    }
                )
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
                danks_history.append(
                    {"pos": my_pos, "kind": "PASS", "rank": None, "cards": [], "lead": False}
                )
                pass_streak += 1

    return samples


def _ppo_update_danks_gpu(
    policy_net: torch.nn.Module,
    ref_net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    transitions: list[tuple],
    device: torch.device,
    ppo_epochs: int = 3,
    batch_size: int = 256,
    clip_eps: float = 0.2,
    kl_coef: float = 0.06,
    val_coef: float = 0.35,
    ent_coef: float = 0.01,
    temp: float = 0.65,
    bc_tensors: tuple | None = None,
    bc_coef: float = 0.0,
) -> dict:
    if not transitions:
        return {"pg_loss": 0.0, "val_loss": 0.0, "kl": 0.0, "ent": 0.0, "bc_loss": 0.0}

    n = len(transitions)
    states = torch.from_numpy(np.stack([t[0] for t in transitions]))
    cands = torch.from_numpy(np.stack([t[1] for t in transitions]))
    masks = torch.from_numpy(np.stack([t[2] for t in transitions]))
    hists = torch.from_numpy(np.stack([t[3] for t in transitions]))
    slots = torch.tensor([t[4] for t in transitions], dtype=torch.long)
    old_lps = torch.tensor([t[5] for t in transitions], dtype=torch.float32)

    advs_raw = torch.tensor([t[6] for t in transitions], dtype=torch.float32)
    advs = (advs_raw - advs_raw.mean()) / (advs_raw.std() + 1e-6)
    returns = torch.tensor([t[7] for t in transitions], dtype=torch.float32)
    weights = torch.tensor([t[8] for t in transitions], dtype=torch.float32)

    policy_net.train()
    ref_net.eval()
    inv_t = 1.0 / max(0.15, temp)

    pg_sum = val_sum = kl_sum = ent_sum = bc_sum = 0.0
    steps = 0

    for _ in range(ppo_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            st_b = states[idx].to(device, non_blocking=True)
            ca_b = cands[idx].to(device, non_blocking=True)
            mk_b = masks[idx].to(device, non_blocking=True)
            hi_b = hists[idx].to(device, non_blocking=True)
            sl_b = slots[idx].to(device, non_blocking=True)
            olp_b = old_lps[idx].to(device, non_blocking=True)
            adv_b = advs[idx].to(device, non_blocking=True)
            ret_b = returns[idx].to(device, non_blocking=True)
            w_b = weights[idx].to(device, non_blocking=True)

            optimizer.zero_grad()
            logits, values = policy_net(st_b, ca_b, mk_b, hi_b)
            scaled = (logits * inv_t).masked_fill(mk_b <= 0, -1e9)
            log_probs = F.log_softmax(scaled, dim=1)
            probs = log_probs.exp()

            new_lp = log_probs.gather(1, sl_b.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(new_lp - olp_b)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
            pg_loss = -torch.sum(w_b * torch.min(surr1, surr2)) / torch.clamp(w_b.sum(), min=1e-6)

            val_pred = values.reshape(-1)
            val_loss = F.mse_loss(val_pred, ret_b)

            with torch.no_grad():
                ref_logits, _ = ref_net(st_b, ca_b, mk_b, hi_b)
                ref_scaled = (ref_logits * inv_t).masked_fill(mk_b <= 0, -1e9)
                ref_lp = F.log_softmax(ref_scaled, dim=1)

            valid = (mk_b > 0).to(logits.dtype)
            kl = torch.sum(probs * (log_probs - ref_lp) * valid, dim=1).mean()
            ent = -torch.sum(probs * log_probs * valid, dim=1).mean()

            loss = pg_loss + val_coef * val_loss + kl_coef * kl - ent_coef * ent

            bc_loss_val = 0.0
            if bc_coef > 0.0 and bc_tensors is not None:
                bc_st, bc_ca, bc_mk, bc_hi, bc_sl, bc_w = bc_tensors
                n_bc = bc_st.shape[0]
                b_idx = torch.randint(0, n_bc, (min(64, n_bc),), device=bc_st.device)
                b_logits, _ = policy_net(bc_st[b_idx], bc_ca[b_idx], bc_mk[b_idx], bc_hi[b_idx])
                b_scaled = b_logits.masked_fill(bc_mk[b_idx] <= 0, -1e9)
                ce_per = F.cross_entropy(b_scaled, bc_sl[b_idx], reduction="none")
                bw = bc_w[b_idx]
                bc_loss = torch.sum(bw * ce_per) / torch.clamp(bw.sum(), min=1e-6)
                loss = loss + bc_coef * bc_loss
                bc_loss_val = float(bc_loss.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
            optimizer.step()

            pg_sum += float(pg_loss.item())
            val_sum += float(val_loss.item())
            kl_sum += float(kl.item())
            ent_sum += float(ent.item())
            bc_sum += bc_loss_val
            steps += 1

    policy_net.eval()
    return {
        "pg_loss": pg_sum / max(1, steps),
        "val_loss": val_sum / max(1, steps),
        "kl": kl_sum / max(1, steps),
        "ent": ent_sum / max(1, steps),
        "bc_loss": bc_sum / max(1, steps),
    }


def main() -> None:
    cpu_cnt = os.cpu_count() or 4
    default_workers = max(1, min(12, cpu_cnt - 2 if cpu_cnt > 4 else cpu_cnt))

    parser = argparse.ArgumentParser(description="Fixed-Level-2 GPU PPO Fine-Tuning for DanKS V3")
    parser.add_argument(
        "--init-checkpoint",
        default=os.path.join("checkpoints", "top10_selector_v3_online.pt"),
        help="Initial DanKS V3 checkpoint .pt path",
    )
    parser.add_argument("--iters", type=int, default=30, help="Self-play RL iterations (default: 30)")
    parser.add_argument("--deals-per-iter", type=int, default=120, help="Mirrored deals/iter (2x games, default: 120)")
    parser.add_argument("--eval-deals", type=int, default=60, help="Unseen mirrored deals for eval (default: 60)")
    parser.add_argument("--eval-every", type=int, default=3, help="Evaluate every N iterations (default: 3)")
    parser.add_argument("--patience", type=int, default=6, help="Early stop patience in evals (default: 6)")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"CPU worker count (default: {default_workers})")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Training GPU device")
    parser.add_argument("--batch-size", type=int, default=256, help="GPU PPO minibatch size (default: 256)")
    parser.add_argument("--ppo-epochs", type=int, default=3, help="PPO epochs per iter (default: 3)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Fine-tuning learning rate (default: 5e-5)")
    parser.add_argument("--kl-coef", type=float, default=0.06, help="KL regularization to initial V3 anchor (default: 0.06)")
    parser.add_argument("--post1-weight", type=float, default=2.0, help="Post-#1 gradient weight multiplier (default: 2.0)")
    parser.add_argument("--we-weight", type=float, default=1.15, help="WE second-mover gradient weight (default: 1.15)")
    parser.add_argument("--sample-temp", type=float, default=0.65, help="Boltzmann exploration temperature (default: 0.65)")
    parser.add_argument("--bc-exports", nargs="*", default=None, help="Platform export .zip files for Baseline BC anchor (default: training/data/*.zip)")
    parser.add_argument("--bc-coef", type=float, default=0.18, help="Platform Baseline BC cross-entropy weight (0 to disable, default: 0.18)")
    parser.add_argument("--bc-seats", default="we", choices=["we", "all"], help="Which Platform Baseline seats to imitate (default: we)")
    parser.add_argument("--tag", default="danks_v3_ft", help="Run tag")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    from DanKS.training.model import build_selector_from_checkpoint

    if not os.path.isfile(args.init_checkpoint):
        raise FileNotFoundError(f"Initial checkpoint not found: {args.init_checkpoint}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_dir = os.path.join(root_dir, "training", "checkpoints", args.tag)
    best_out = os.path.join(root_dir, "checkpoints", f"{args.tag}_best.pt")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.dirname(best_out), exist_ok=True)

    print(
        f"=== DanKS V3 Fixed-Level-2 Fine-Tuning ({args.tag}) ===\n"
        f"Init: {args.init_checkpoint} | GPU: {device} ({gpu_name}) | CPU Workers: {args.workers}\n"
        f"Iters: {args.iters} x {args.deals_per_iter*2} games = {args.iters*args.deals_per_iter*2} games | "
        f"Post1Weight={args.post1_weight} KL={args.kl_coef} LR={args.lr}",
        flush=True,
    )

    base_payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    policy_net = build_selector_from_checkpoint(base_payload, device=device)
    ref_net = copy.deepcopy(policy_net).to(device).eval()

    # Load or extract Platform Baseline BC imitation anchor (default: WE defense steps)
    bc_tensors = None
    if args.bc_coef > 0.0:
        data_dir = os.path.join(root_dir, "training", "data")
        bc_exports = args.bc_exports or sorted(glob.glob(os.path.join(data_dir, "*.zip")))
        if bc_exports:
            t_bc = time.perf_counter()
            n_g = len(load_games_from_exports(bc_exports))
            cache_file = os.path.join(data_dir, f"danks_bc_cache_{n_g}g_{args.bc_seats}.pt")
            if os.path.exists(cache_file):
                bc_samples = torch.load(cache_file, weights_only=False)
                print(
                    f"Loaded {len(bc_samples)} cached DanKS Baseline BC steps ({args.bc_seats}) "
                    f"from {cache_file} in {time.perf_counter()-t_bc:.1f}s",
                    flush=True,
                )
            else:
                bc_samples = _extract_danks_bc_samples(bc_exports, bc_seats=args.bc_seats)
                torch.save(bc_samples, cache_file)
                print(
                    f"Extracted {len(bc_samples)} DanKS Baseline BC steps ({args.bc_seats}, {n_g} games) "
                    f"-> cached {cache_file} in {time.perf_counter()-t_bc:.1f}s",
                    flush=True,
                )
            if bc_samples:
                bc_tensors = (
                    torch.from_numpy(np.stack([s[0] for s in bc_samples])).to(device),
                    torch.from_numpy(np.stack([s[1] for s in bc_samples])).to(device),
                    torch.from_numpy(np.stack([s[2] for s in bc_samples])).to(device),
                    torch.from_numpy(np.stack([s[3] for s in bc_samples])).to(device),
                    torch.tensor([s[4] for s in bc_samples], dtype=torch.long, device=device),
                    torch.tensor([s[5] for s in bc_samples], dtype=torch.float32, device=device),
                )

    ref_ckpt = os.path.join(ckpt_dir, "anchor_v3.pt")
    cur_ckpt = os.path.join(ckpt_dir, "cur_v3.pt")
    _save_danks_checkpoint(base_payload, ref_net, ref_ckpt)
    _save_danks_checkpoint(base_payload, policy_net, cur_ckpt)

    optimizer = torch.optim.AdamW(policy_net.parameters(), lr=args.lr, weight_decay=1e-4)
    eval_deals = make_random_deals(args.eval_deals, seed_start=880001)
    snapshots = [ref_ckpt]
    best_eval_diff = -1e9
    no_improve = 0
    total_games = 0

    # Ensure arena eval uses CPU workers without multi-process CUDA conflicts
    os.environ.setdefault("DANKS_DEVICE", "cpu")
    os.environ.setdefault("DANKS_ENABLE_PRO", "0")

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        _save_danks_checkpoint(base_payload, policy_net, cur_ckpt)

        deals = make_random_deals(args.deals_per_iter, seed_start=args.seed * 1000 + it * 37)
        rng_pool = random.Random(args.seed + it)
        tasks = []
        for di, d in enumerate(deals):
            u = rng_pool.random()
            if u < 0.50:
                opp = ref_ckpt
            elif u < 0.80 and snapshots:
                opp = rng_pool.choice(snapshots)
            else:
                opp = cur_ckpt
            tasks.append((di, d, cur_ckpt, opp, args.sample_temp, it * 100000, args.post1_weight, args.we_weight))

        if args.workers > 1:
            with mp.Pool(processes=min(args.workers, len(tasks))) as pool:
                results = pool.map(_worker_danks_pair, tasks)
        else:
            results = [_worker_danks_pair(t) for t in tasks]

        transitions = []
        pol_pts = opp_pts = pol_wins = viols = 0
        for r in results:
            pol_pts += r["pol_pts"]
            opp_pts += r["opp_pts"]
            pol_wins += r["pol_wins"]
            viols += r["violations"]
            transitions.extend(r["transitions"])

        n_it_games = args.deals_per_iter * 2
        total_games += n_it_games
        sim_sec = time.perf_counter() - t0

        t_upd = time.perf_counter()
        stats = _ppo_update_danks_gpu(
            policy_net,
            ref_net,
            optimizer,
            transitions,
            device,
            ppo_epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            kl_coef=args.kl_coef,
            temp=args.sample_temp,
            bc_tensors=bc_tensors,
            bc_coef=args.bc_coef,
        )
        gpu_sec = time.perf_counter() - t_upd

        print(
            f"[Iter {it:02d}/{args.iters} | {total_games:5d} games] "
            f"SelfPlay={pol_pts}:{opp_pts} (win={pol_wins/n_it_games*100:.1f}%, viol={viols}) | "
            f"steps={len(transitions)} | pg={stats['pg_loss']:+.4f} val={stats['val_loss']:.3f} "
            f"kl={stats['kl']:.4f} bc={stats['bc_loss']:.3f} | sim={sim_sec:.1f}s gpu={gpu_sec:.2f}s",
            flush=True,
        )

        if it % 3 == 0:
            snap = os.path.join(ckpt_dir, f"snap_it{it:02d}.pt")
            _save_danks_checkpoint(base_payload, policy_net, snap)
            snapshots.append(snap)
            if len(snapshots) > 10:
                snapshots = [ref_ckpt] + snapshots[-9:]

        if it % args.eval_every == 0 or it == args.iters:
            _save_danks_checkpoint(base_payload, policy_net, cur_ckpt)
            ev = evaluate_matchup(f"danks:{cur_ckpt}", f"danks:{ref_ckpt}", eval_deals, workers=args.workers, enable_pimc=False)
            diff_pg = ev["net_pts"] / max(1, ev["games"])
            print(
                f"  >>> [ARENA EVAL it={it:02d} vs initial V3 ({ev['games']} unseen games)] "
                f"Score={ev['a_pts']}:{ev['b_pts']} | diff/g={diff_pg:+.3f} | "
                f"win={ev['win_rate']*100:.1f}% | viol={ev['a_viol']} | p95={ev['p95_ms']:.1f}ms",
                flush=True,
            )
            if ev["a_viol"] == 0 and diff_pg > best_eval_diff:
                best_eval_diff = diff_pg
                no_improve = 0
                shutil.copyfile(cur_ckpt, best_out)
                print(f"  *** New Best Fine-Tuned V3 (diff/g={best_eval_diff:+.3f}) -> {best_out}", flush=True)
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping after {args.patience} evals without improvement.", flush=True)
                    break

    print(
        f"\n=== Finished DanKS V3 Fine-Tuning ===\n"
        f"Total Games: {total_games} | Best diff/g vs initial V3: {best_eval_diff:+.3f}\n"
        f"Best Checkpoint: {best_out}",
        flush=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
