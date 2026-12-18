#!/usr/bin/env python3
"""GPU Self-Play RL (BC Warm-Start -> League Mirrored Self-Play -> PPO + KL Anchor).

Designed for Windows / Linux / macOS with NVIDIA GPU (e.g., RTX 4070 Ti SUPER 16GB)
and multi-core CPU parallel mirrored simulation. Exports lightweight pure-Python JSON
(`guandan_ai/models/q_net_best.json`) for zero-dependency ECS deployment.

Quick start (5,000-game smoke/first-pass run, ~10-25 min):
    python -u training/train_gpu_rl.py --iters 15 --deals-per-iter 180

Full convergence run (20,000 games, ~1-3 hours):
    python -u training/train_gpu_rl.py --iters 50 --deals-per-iter 200 --eval-deals 100
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.features import ACTION_DIM, STATE_DIM
from guandan_ai.nn_eval import load_qnet
from guandan_ai.strategy import choose_action
from guandan_ai.tracker import TrackerRegistry
from scripts.simulate_match import StrategicAgentWrapper, simulate_single_game
from training.dataset import (
    extract_baseline_imitation_samples,
    load_games_from_exports,
)
from training.eval_arena import evaluate_matchup, make_random_deals
from training.model import SplitActionValueNet


# ---------------------------------------------------------------------------
# Recording Agent for Mirrored Self-Play (CPU worker)
# ---------------------------------------------------------------------------

class RecordingStrategicAgent:
    """Wraps production strategy via trace_out to record (state, cands, chosen_idx, old_logp, is_post1)."""

    def __init__(
        self,
        qnet: object,
        temperature: float = 0.55,
        epsilon: float = 0.03,
        rng: random.Random | None = None,
    ) -> None:
        self.registry = TrackerRegistry()
        self.qnet = qnet
        self.temperature = temperature
        self.epsilon = epsilon
        self.rng = rng or random.Random()
        self.trajectory: list[tuple[list[float], list[list[float]], int, float, bool]] = []

    def act(self, req: dict) -> dict:
        state = self.registry.get_or_create(req)
        ctx = state.update(req)
        trace: dict = {}

        resp = choose_action(
            req,
            state,
            ctx,
            time_budget_sec=0.45,
            enable_pimc=False,
            qnet=self.qnet,
            nn_temperature=self.temperature,
            nn_epsilon=self.epsilon,
            rng=self.rng,
            trace_out=trace,
        )

        act_feats = trace.get("action_vecs")
        if act_feats and len(act_feats) >= 2 and "state_vec" in trace and "chosen_idx" in trace:
            st_feat = trace["state_vec"]
            chosen_idx = int(trace["chosen_idx"])
            raw_scores = self.qnet.score_batch(st_feat, act_feats)
            t = max(0.15, self.temperature)
            scaled = [s / t for s in raw_scores]
            m_val = max(scaled)
            exps = [math.exp(x - m_val) for x in scaled]
            z = sum(exps)
            old_logp = math.log(max(1e-12, exps[chosen_idx] / z))
            is_post1 = bool(req.get("finished"))
            self.trajectory.append((st_feat, act_feats, chosen_idx, old_logp, is_post1))

        return resp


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


def _worker_selfplay_pair(task: tuple) -> dict:
    """Top-level multiprocessing worker (Windows spawn-safe) running 1 mirrored deal (2 games)."""
    (
        deal_idx,
        deal,
        policy_path,
        opp_path,
        sample_temp,
        sample_eps,
        seed_offset,
        post1_weight,
        we_weight,
    ) = task
    policy_qnet = load_qnet(policy_path)
    opp_qnet = load_qnet(opp_path) if opp_path else policy_qnet

    rng = random.Random(seed_offset + deal_idx * 97)
    ih = deal["initialHands"]
    seed = int(deal.get("seed") or (50000 + deal_idx))

    # Game 1: Policy sits SN, Opponent sits WE
    rec_s1 = RecordingStrategicAgent(policy_qnet, temperature=sample_temp, epsilon=sample_eps, rng=rng)
    rec_n1 = RecordingStrategicAgent(policy_qnet, temperature=sample_temp, epsilon=sample_eps, rng=rng)
    opp_e1 = StrategicAgentWrapper(time_budget_sec=0.45, enable_pimc=False, qnet=opp_qnet)
    opp_w1 = StrategicAgentWrapper(time_budget_sec=0.45, enable_pimc=False, qnet=opp_qnet)
    r1 = simulate_single_game(
        {"S": rec_s1, "N": rec_n1, "E": opp_e1, "W": opp_w1},
        game_no=deal_idx * 2 + 1,
        seed=seed,
        initial_hands=ih,
    )
    sn1, we1 = r1["sn_score"], r1["we_score"]

    # Game 2 (mirrored): Policy sits WE, Opponent sits SN
    rec_e2 = RecordingStrategicAgent(policy_qnet, temperature=sample_temp, epsilon=sample_eps, rng=rng)
    rec_w2 = RecordingStrategicAgent(policy_qnet, temperature=sample_temp, epsilon=sample_eps, rng=rng)
    opp_s2 = StrategicAgentWrapper(time_budget_sec=0.45, enable_pimc=False, qnet=opp_qnet)
    opp_n2 = StrategicAgentWrapper(time_budget_sec=0.45, enable_pimc=False, qnet=opp_qnet)
    r2 = simulate_single_game(
        {"S": opp_s2, "N": opp_n2, "E": rec_e2, "W": rec_w2},
        game_no=deal_idx * 2 + 2,
        seed=seed,
        initial_hands=ih,
    )
    sn2, we2 = r2["sn_score"], r2["we_score"]

    # Mirrored variance-reduced advantage with double-up reward shaping:
    raw_r1 = _shaped_score(sn1, we1)
    raw_r2 = _shaped_score(we2, sn2)
    deal_adv = 0.5 * (raw_r1 + raw_r2)

    adv1 = 0.75 * deal_adv + 0.25 * raw_r1
    adv2 = 0.75 * deal_adv + 0.25 * raw_r2

    transitions = []
    for st, acts, idx, lp, is_post1 in rec_s1.trajectory + rec_n1.trajectory:
        w = post1_weight if is_post1 else 1.0
        transitions.append((st, acts, idx, lp, adv1, w))
    for st, acts, idx, lp, is_post1 in rec_e2.trajectory + rec_w2.trajectory:
        w = (post1_weight if is_post1 else 1.0) * we_weight
        transitions.append((st, acts, idx, lp, adv2, w))

    return {
        "pol_pts": sn1 + we2,
        "opp_pts": we1 + sn2,
        "pol_wins": (1 if sn1 > 0 else 0) + (1 if we2 > 0 else 0),
        "violations": r1["violations"]["SN"] + r2["violations"]["WE"],
        "transitions": transitions,
    }


# ---------------------------------------------------------------------------
# GPU Training Helpers (BC Warm-Start & PPO + KL Anchor)
# ---------------------------------------------------------------------------

def _to_device_bc(samples: list[dict], device: torch.device) -> list[tuple]:
    out = []
    for s in samples:
        st = torch.tensor(s["state_vec"], dtype=torch.float32, device=device)
        acts = torch.tensor(s["action_vecs"], dtype=torch.float32, device=device)
        tgt = torch.tensor(s["target_idx"], dtype=torch.long, device=device)
        out.append((st, acts, tgt))
    return out


def _train_bc_warmstart(
    bc_data: list[tuple],
    device: torch.device,
    epochs: int = 25,
    lr: float = 1.5e-3,
    wd: float = 1.5e-2,
    temp: float = 0.5,
    batch_size: int = 64,
    seed: int = 42,
    hidden1: int = 64,
    hidden2: int = 32,
) -> SplitActionValueNet:
    random.seed(seed)
    torch.manual_seed(seed)
    net = SplitActionValueNet(STATE_DIM, ACTION_DIM, hidden1=hidden1, hidden2=hidden2, dropout=0.30).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for ep in range(1, epochs + 1):
        net.train()
        order = list(range(len(bc_data)))
        random.shuffle(order)
        total_loss = 0.0
        correct = 0
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            opt.zero_grad()
            loss_acc = torch.tensor(0.0, device=device)
            for idx in b_idx:
                st, acts, tgt = bc_data[idx]
                sc = net.score_candidates(st, acts)
                loss_acc = loss_acc + F.cross_entropy((sc / temp).unsqueeze(0), tgt.unsqueeze(0))
                if int(torch.argmax(sc).item()) == int(tgt.item()):
                    correct += 1
            loss = loss_acc / len(b_idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item()) * len(b_idx)
        sched.step()
        if ep in (1, epochs // 2, epochs):
            print(
                f"  [BC Warm-Start] ep {ep:02d}/{epochs}: "
                f"loss={total_loss/max(1,len(bc_data)):.4f} top1={correct/max(1,len(bc_data))*100:.2f}%",
                flush=True,
            )
    net.eval()
    return net


def _ppo_update_gpu(
    policy_net: SplitActionValueNet,
    ref_net: SplitActionValueNet,
    optimizer: torch.optim.Optimizer,
    transitions: list[tuple],
    bc_data: list[tuple],
    device: torch.device,
    ppo_epochs: int = 4,
    batch_size: int = 128,
    clip_eps: float = 0.2,
    kl_coef: float = 0.08,
    ent_coef: float = 0.01,
    bc_anchor_coef: float = 0.15,
    temp: float = 0.55,
) -> dict:
    if not transitions:
        return {"pg_loss": 0.0, "kl": 0.0, "ent": 0.0, "bc_loss": 0.0}

    # Normalize advantages across the iteration batch
    advs = [t[4] for t in transitions]
    mean_a = sum(advs) / len(advs)
    var_a = sum((a - mean_a) ** 2 for a in advs) / max(1, len(advs))
    std_a = math.sqrt(var_a) + 1e-6

    gpu_trans = []
    for st, acts, idx, old_lp, adv, w in transitions:
        gpu_trans.append(
            (
                torch.tensor(st, dtype=torch.float32, device=device),
                torch.tensor(acts, dtype=torch.float32, device=device),
                int(idx),
                float(old_lp),
                (float(adv) - mean_a) / std_a,
                float(w),
            )
        )

    policy_net.train()
    ref_net.eval()
    inv_t = 1.0 / max(0.15, temp)

    pg_sum = kl_sum = ent_sum = bc_sum = 0.0
    n_steps = 0

    for _ in range(ppo_epochs):
        order = list(range(len(gpu_trans)))
        random.shuffle(order)
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            optimizer.zero_grad()
            pg_acc = torch.tensor(0.0, device=device)
            kl_acc = torch.tensor(0.0, device=device)
            ent_acc = torch.tensor(0.0, device=device)
            w_sum = 0.0

            for i in b_idx:
                st, acts, chosen_idx, old_lp, adv, w = gpu_trans[i]
                logits = policy_net.score_candidates(st, acts) * inv_t
                log_probs = F.log_softmax(logits, dim=0)
                probs = log_probs.exp()

                new_lp = log_probs[chosen_idx]
                ratio = torch.exp(new_lp - old_lp)
                adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                pg_acc = pg_acc - w * torch.min(surr1, surr2)
                w_sum += w

                with torch.no_grad():
                    ref_logits = ref_net.score_candidates(st, acts) * inv_t
                    ref_log_probs = F.log_softmax(ref_logits, dim=0)
                kl = torch.sum(probs * (log_probs - ref_log_probs))
                ent = -torch.sum(probs * log_probs)
                kl_acc = kl_acc + kl
                ent_acc = ent_acc + ent

            nb = len(b_idx)
            pg_loss = pg_acc / max(1e-6, w_sum)
            kl_loss = kl_acc / nb
            ent_loss = ent_acc / nb
            total_loss = pg_loss + kl_coef * kl_loss - ent_coef * ent_loss

            # Optional BC anchor regularization to preserve platform Baseline adaptation
            bc_loss_val = 0.0
            if bc_anchor_coef > 0.0 and bc_data:
                bc_batch = random.sample(bc_data, min(32, len(bc_data)))
                bc_acc = torch.tensor(0.0, device=device)
                for st_b, acts_b, tgt_b in bc_batch:
                    sc_b = policy_net.score_candidates(st_b, acts_b)
                    bc_acc = bc_acc + F.cross_entropy((sc_b / 0.5).unsqueeze(0), tgt_b.unsqueeze(0))
                bc_loss = bc_acc / len(bc_batch)
                total_loss = total_loss + bc_anchor_coef * bc_loss
                bc_loss_val = float(bc_loss.item())

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.5)
            optimizer.step()

            pg_sum += float(pg_loss.item())
            kl_sum += float(kl_loss.item())
            ent_sum += float(ent_loss.item())
            bc_sum += bc_loss_val
            n_steps += 1

    policy_net.eval()
    return {
        "pg_loss": pg_sum / max(1, n_steps),
        "kl": kl_sum / max(1, n_steps),
        "ent": ent_sum / max(1, n_steps),
        "bc_loss": bc_sum / max(1, n_steps),
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    cpu_cnt = os.cpu_count() or 4
    default_workers = max(1, min(16, cpu_cnt - 2 if cpu_cnt > 4 else cpu_cnt))

    parser = argparse.ArgumentParser(description="GPU Self-Play RL for Guandan AI")
    parser.add_argument("--exports", nargs="*", default=None, help="Platform export .zip files (default: training/data/*.zip)")
    parser.add_argument("--iters", type=int, default=30, help="Number of RL self-play iterations (default: 30)")
    parser.add_argument("--deals-per-iter", type=int, default=200, help="Mirrored deals per iter (2x games, default: 200 -> 400 games/iter)")
    parser.add_argument("--eval-deals", type=int, default=100, help="Unseen mirrored deals for arena evaluation (default: 100 -> 200 games)")
    parser.add_argument("--eval-every", type=int, default=3, help="Evaluate every N iterations (default: 3)")
    parser.add_argument("--patience", type=int, default=6, help="Early stop after N evals without improvement (default: 6)")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"CPU worker processes (default: {default_workers})")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Torch device (default: auto)")
    parser.add_argument("--bc-epochs", type=int, default=25, help="GPU BC warm-start epochs (default: 25)")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per iteration (default: 4)")
    parser.add_argument("--lr", type=float, default=3e-4, help="RL learning rate (default: 3e-4)")
    parser.add_argument("--kl-coef", type=float, default=0.08, help="KL anchor weight to BC reference (default: 0.08)")
    parser.add_argument("--bc-anchor-coef", type=float, default=0.15, help="BC anchor cross-entropy mix (default: 0.15)")
    parser.add_argument("--sample-temp", type=float, default=0.55, help="Self-play exploration temperature (default: 0.55)")
    parser.add_argument("--hidden1", type=int, default=64, help="Policy MLP hidden1 width (default: 64)")
    parser.add_argument("--hidden2", type=int, default=32, help="Policy MLP hidden2 width (default: 32)")
    parser.add_argument("--post1-weight", type=float, default=2.2, help="Loss weight multiplier for Post-#1 steps (default: 2.2)")
    parser.add_argument("--we-weight", type=float, default=1.2, help="Loss weight multiplier for WE second-mover steps (default: 1.2)")
    parser.add_argument("--no-pb-sweep", action="store_true", help="Skip final pass_bias sweep on best checkpoint")
    parser.add_argument("--tag", type=str, default="gpu_rl", help="Model tag prefix")
    parser.add_argument("--no-auto-export", action="store_true", help="Do not overwrite guandan_ai/models/q_net_best.json")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root_dir, "training", "data")
    ckpt_dir = os.path.join(root_dir, "training", "checkpoints", args.tag)
    models_dir = os.path.join(root_dir, "guandan_ai", "models")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    exports = args.exports or sorted(glob.glob(os.path.join(data_dir, "*.zip")))
    if not exports:
        raise FileNotFoundError(f"No export .zip files found in {data_dir}")

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"=== GPU Self-Play RL ({args.tag}) ===\n"
        f"Device: {device} ({gpu_name}) | Net: {args.hidden1}->{args.hidden2} | CPU Workers: {args.workers} | "
        f"Post1Weight: {args.post1_weight} | WEWeight: {args.we_weight} | "
        f"Iters: {args.iters} x {args.deals_per_iter*2} games = {args.iters*args.deals_per_iter*2} total games",
        flush=True,
    )

    # 1. Load deduplicated platform games & run GPU BC Warm-Start (with disk cache)
    t0 = time.perf_counter()
    games = load_games_from_exports(exports)
    cache_path = os.path.join(data_dir, f"bc_cache_{len(games)}g.pt")
    if os.path.exists(cache_path):
        samples = torch.load(cache_path, weights_only=False)
        print(
            f"Loaded {len(games)} unique games -> {len(samples)} cached BC steps from {cache_path} "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    else:
        samples = extract_baseline_imitation_samples(games, max_cands=28)
        torch.save(samples, cache_path)
        print(
            f"Loaded {len(games)} unique games from {len(exports)} zips -> "
            f"{len(samples)} BC steps (cached to {cache_path}) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    bc_data = _to_device_bc(samples, device)

    policy_net = _train_bc_warmstart(
        bc_data,
        device,
        epochs=args.bc_epochs,
        seed=args.seed,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
    )
    ref_net = copy.deepcopy(policy_net).to(device)
    ref_net.eval()

    ref_json = os.path.join(ckpt_dir, "ref_bc.json")
    cur_json = os.path.join(ckpt_dir, "cur_policy.json")
    best_rl_json = os.path.join(ckpt_dir, "best_rl.json")
    live_best_json = os.path.join(models_dir, "q_net_best.json")

    ref_net.export_to_json(ref_json, name=f"{args.tag}_ref_bc")
    policy_net.export_to_json(cur_json, name=f"{args.tag}_it0")

    # Baseline opponent for arena evaluation: existing live q_net_best.json if present, else ref_bc.json
    eval_baseline = live_best_json if os.path.exists(live_best_json) else ref_json
    eval_deals = make_random_deals(args.eval_deals, seed_start=990001)
    print(f"Arena Eval Baseline: {eval_baseline} ({len(eval_deals)*2} unseen mirrored games)", flush=True)

    optimizer = torch.optim.AdamW(policy_net.parameters(), lr=args.lr, weight_decay=1e-3)
    snapshots: list[str] = [ref_json]
    best_eval_diff = -1e9
    no_improve_evals = 0
    total_games_played = 0

    for it in range(1, args.iters + 1):
        it_t0 = time.perf_counter()
        policy_net.export_to_json(cur_json, name=f"{args.tag}_it{it}")

        # Build mirrored self-play tasks with League Opponent Pool:
        # 40% BC ref, 40% historical snapshot, 20% current self
        deals = make_random_deals(args.deals_per_iter, seed_start=args.seed * 1000 + it * 31)
        rng_pool = random.Random(args.seed + it)
        tasks = []
        for di, d in enumerate(deals):
            u = rng_pool.random()
            if u < 0.40:
                opp_path = ref_json
            elif u < 0.80 and snapshots:
                opp_path = rng_pool.choice(snapshots)
            else:
                opp_path = cur_json
            tasks.append(
                (
                    di,
                    d,
                    cur_json,
                    opp_path,
                    args.sample_temp,
                    0.03,
                    it * 100000,
                    args.post1_weight,
                    args.we_weight,
                )
            )

        if args.workers > 1:
            with mp.Pool(processes=min(args.workers, len(tasks))) as pool:
                results = pool.map(_worker_selfplay_pair, tasks)
        else:
            results = [_worker_selfplay_pair(t) for t in tasks]

        transitions = []
        pol_pts = opp_pts = pol_wins = viols = 0
        for r in results:
            pol_pts += r["pol_pts"]
            opp_pts += r["opp_pts"]
            pol_wins += r["pol_wins"]
            viols += r["violations"]
            transitions.extend(r["transitions"])

        n_it_games = args.deals_per_iter * 2
        total_games_played += n_it_games
        sim_sec = time.perf_counter() - it_t0

        # GPU PPO + KL update
        upd_t0 = time.perf_counter()
        stats = _ppo_update_gpu(
            policy_net,
            ref_net,
            optimizer,
            transitions,
            bc_data,
            device,
            ppo_epochs=args.ppo_epochs,
            kl_coef=args.kl_coef,
            bc_anchor_coef=args.bc_anchor_coef,
            temp=args.sample_temp,
        )
        upd_sec = time.perf_counter() - upd_t0

        print(
            f"[Iter {it:02d}/{args.iters} | {total_games_played:5d} games] "
            f"SelfPlay={pol_pts}:{opp_pts} (win={pol_wins/n_it_games*100:.1f}%, viol={viols}) | "
            f"steps={len(transitions)} | pg={stats['pg_loss']:+.4f} kl={stats['kl']:.4f} "
            f"bc={stats['bc_loss']:.3f} | sim={sim_sec:.1f}s gpu={upd_sec:.1f}s",
            flush=True,
        )

        # Save periodic snapshot to League Pool
        if it % 3 == 0:
            snap_path = os.path.join(ckpt_dir, f"snap_it{it:02d}.json")
            policy_net.export_to_json(snap_path, name=f"{args.tag}_it{it}")
            snapshots.append(snap_path)
            if len(snapshots) > 12:
                snapshots = [ref_json] + snapshots[-11:]

        # Periodic Unseen Mirrored Arena Evaluation
        if it % args.eval_every == 0 or it == args.iters:
            policy_net.export_to_json(cur_json, name=f"{args.tag}_it{it}")
            ev = evaluate_matchup(cur_json, eval_baseline, eval_deals, workers=args.workers, enable_pimc=False)
            diff_pg = ev["net_pts"] / max(1, ev["games"])
            print(
                f"  >>> [ARENA EVAL it={it:02d} vs baseline ({ev['games']} unseen games)] "
                f"Score={ev['a_pts']}:{ev['b_pts']} | diff/g={diff_pg:+.3f} | "
                f"win={ev['win_rate']*100:.1f}% | viol={ev['a_viol']} | p95={ev['p95_ms']:.1f}ms",
                flush=True,
            )
            if ev["a_viol"] == 0 and diff_pg > best_eval_diff:
                best_eval_diff = diff_pg
                no_improve_evals = 0
                policy_net.export_to_json(best_rl_json, name=f"{args.tag}_best_it{it}")
                print(f"  *** New Best RL Model (diff/g={best_eval_diff:+.3f}) -> {best_rl_json}", flush=True)
                if not args.no_auto_export and best_eval_diff > 0.0:
                    shutil.copyfile(best_rl_json, live_best_json)
                    print(f"  *** Auto-exported to {live_best_json}", flush=True)
            else:
                no_improve_evals += 1
                if no_improve_evals >= args.patience:
                    print(
                        f"Early stopping: no arena improvement for {args.patience} consecutive evals "
                        f"(best diff/g={best_eval_diff:+.3f}).",
                        flush=True,
                    )
                    break

    # Final pass_bias calibration sweep on best RL checkpoint
    if not args.no_pb_sweep and os.path.exists(best_rl_json):
        print("\n=== Final pass_bias Sweep on Best RL Checkpoint ===", flush=True)
        with open(best_rl_json, "r", encoding="utf-8") as f:
            best_payload = json.load(f)
        best_pb = float(best_payload.get("pass_bias", 0.0))
        best_pb_diff = best_eval_diff
        best_pb_payload = best_payload
        for pb in (0.0, -0.06, -0.12):
            cand_payload = copy.deepcopy(best_payload)
            cand_payload["pass_bias"] = pb
            pb_lbl = f"pb{int(round(abs(pb) * 100)):02d}" if pb < 0 else "pb00"
            cand_payload["name"] = f"{best_payload.get('name', args.tag)}_{pb_lbl}"
            tmp_pb_path = os.path.join(ckpt_dir, f"sweep_{pb_lbl}.json")
            with open(tmp_pb_path, "w", encoding="utf-8") as f:
                json.dump(cand_payload, f, separators=(",", ":"))
            ev_pb = evaluate_matchup(tmp_pb_path, eval_baseline, eval_deals, workers=args.workers, enable_pimc=False)
            diff_pb = ev_pb["net_pts"] / max(1, ev_pb["games"])
            print(
                f"  pass_bias={pb:+.2f}: Score={ev_pb['a_pts']}:{ev_pb['b_pts']} | "
                f"diff/g={diff_pb:+.3f} | win={ev_pb['win_rate']*100:.1f}% | viol={ev_pb['a_viol']}",
                flush=True,
            )
            if ev_pb["a_viol"] == 0 and diff_pb > best_pb_diff:
                best_pb_diff = diff_pb
                best_pb = pb
                best_pb_payload = cand_payload
        with open(best_rl_json, "w", encoding="utf-8") as f:
            json.dump(best_pb_payload, f, separators=(",", ":"))
        best_eval_diff = best_pb_diff
        print(f"  Selected pass_bias={best_pb:+.2f} (diff/g={best_eval_diff:+.3f}) -> {best_rl_json}", flush=True)
        if not args.no_auto_export and best_eval_diff > 0.0:
            shutil.copyfile(best_rl_json, live_best_json)
            print(f"  *** Auto-exported calibrated model to {live_best_json}", flush=True)

    print(
        f"\n=== Finished GPU Self-Play RL ===\n"
        f"Total Self-Play Games: {total_games_played} | Best Arena diff/g vs baseline: {best_eval_diff:+.3f}\n"
        f"Best RL Checkpoint: {best_rl_json}",
        flush=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
