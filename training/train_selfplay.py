"""Stage 2: Mirrored Winner Expert Iteration (ExIt) + DMC calibration + BC parameter anchoring."""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.cards import FULL_DECK_CARDS, sort_hand
from guandan_ai.features import ACTION_DIM, STATE_DIM
from guandan_ai.nn_eval import PurePythonQNet
from guandan_ai.strategy import choose_action
from guandan_ai.tracker import TrackerRegistry
from scripts.simulate_match import simulate_single_game
from training.eval_arena import evaluate_matchup, make_random_deals
from training.model import SplitActionValueNet


class _TraceAgent:
    """Agent running either PurePythonQNet or heuristic while recording ExIt decision tuples."""

    def __init__(
        self,
        qnet: PurePythonQNet | None,
        temperature: float = 0.0,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
    ) -> None:
        self.registry = TrackerRegistry()
        self.qnet = qnet
        self.temperature = temperature
        self.epsilon = epsilon
        self.rng = rng
        # List of (state_vec, action_vecs, chosen_idx)
        self.traces: list[tuple[list[float], list[list[float]], int]] = []

    def act(self, req: dict) -> dict:
        state = self.registry.get_or_create(req)
        ctx = state.update(req)
        step_trace: dict = {}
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
            trace_out=step_trace,
        )
        if "state_vec" in step_trace and "action_vecs" in step_trace:
            self.traces.append(
                (
                    step_trace["state_vec"],
                    step_trace["action_vecs"],
                    int(step_trace["chosen_idx"]),
                )
            )
        return resp


def _worker_exit_pair(task: tuple) -> tuple[int, list[tuple]]:
    """Simulate one mirrored pair and emit full decision tuples from the winning side."""
    pair_seed, learner_json, opp_kind, opp_json, temperature, epsilon = task

    rng = random.Random(pair_seed)
    deck = list(FULL_DECK_CARDS)
    rng.shuffle(deck)
    ih = {
        "S": sort_hand(deck[0:27]),
        "E": sort_hand(deck[27:54]),
        "N": sort_hand(deck[54:81]),
        "W": sort_hand(deck[81:108]),
    }

    q_learn = PurePythonQNet.from_json(learner_json)
    q_opp = PurePythonQNet.from_json(opp_json) if (opp_kind == "qnet" and opp_json) else None

    # Game 1: Learner sits SN, Opponent sits WE
    l_s = _TraceAgent(q_learn, temperature=temperature, epsilon=epsilon, rng=rng)
    l_n = _TraceAgent(q_learn, temperature=temperature, epsilon=epsilon, rng=rng)
    o_e = _TraceAgent(q_opp, temperature=0.0, epsilon=0.0, rng=rng)
    o_w = _TraceAgent(q_opp, temperature=0.0, epsilon=0.0, rng=rng)
    r1 = simulate_single_game(
        {"S": l_s, "N": l_n, "E": o_e, "W": o_w},
        game_no=1,
        seed=pair_seed,
        initial_hands=ih,
    )
    diff1 = float(r1["sn_score"] - r1["we_score"])

    # Game 2 (mirrored): Learner sits WE, Opponent sits SN
    o_s = _TraceAgent(q_opp, temperature=0.0, epsilon=0.0, rng=rng)
    o_n = _TraceAgent(q_opp, temperature=0.0, epsilon=0.0, rng=rng)
    l_e = _TraceAgent(q_learn, temperature=temperature, epsilon=epsilon, rng=rng)
    l_w = _TraceAgent(q_learn, temperature=temperature, epsilon=epsilon, rng=rng)
    r2 = simulate_single_game(
        {"S": o_s, "N": o_n, "E": l_e, "W": l_w},
        game_no=2,
        seed=pair_seed,
        initial_hands=ih,
    )
    diff2 = float(r2["we_score"] - r2["sn_score"])

    pair_net = 0.5 * (diff1 + diff2)
    if pair_net == 0.0:
        return 0, []

    if pair_net > 0.0:
        winner_traces = l_s.traces + l_n.traces + l_e.traces + l_w.traces
        win_side = 1
    else:
        winner_traces = o_e.traces + o_w.traces + o_s.traces + o_n.traces
        win_side = -1

    mag = abs(pair_net)
    weight = min(1.5, 0.4 + 0.4 * mag)
    out = [(sv, avs, cidx, weight, mag) for (sv, avs, cidx) in winner_traces]
    return win_side, out


def _eval_bc_top1(net: SplitActionValueNet, bc_val_tensors: list[tuple]) -> float:
    if not bc_val_tensors:
        return 0.0
    net.eval()
    hit = 0
    with torch.no_grad():
        for st, acts, tgt in bc_val_tensors:
            sc = net.score_candidates(st, acts)
            if int(torch.argmax(sc).item()) == int(tgt.item()):
                hit += 1
    return hit / len(bc_val_tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Mirrored Winner ExIt Self-Play RL.")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--games-per-gen", type=int, default=160, help="Total mirrored games per gen (must be even)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs-per-gen", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--bc-reg", type=float, default=0.04)
    parser.add_argument("--anchor-reg", type=float, default=0.02)
    parser.add_argument("--dmc-reg", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root_dir, "guandan_ai", "models")
    ckpt_dir = os.path.join(root_dir, "training", "checkpoints")
    data_dir = os.path.join(root_dir, "training", "data")
    os.makedirs(ckpt_dir, exist_ok=True)

    bc_ckpt = os.path.join(ckpt_dir, "bc_best.pt")
    bc_json = os.path.join(models_dir, "q_net_bc.json")
    best_json = os.path.join(models_dir, "q_net_best.json")
    cur_json = os.path.join(ckpt_dir, "sp_current.json")
    best_ckpt = os.path.join(ckpt_dir, "sp_best.pt")

    if not os.path.isfile(bc_ckpt) or not os.path.isfile(bc_json):
        raise FileNotFoundError("Run training/train_imitation.py first.")

    # Always reset best_json / best_ckpt from current Stage-1 BC model on fresh start
    shutil.copy2(bc_json, best_json)
    shutil.copy2(bc_ckpt, best_ckpt)

    p_deals_path = os.path.join(data_dir, "platform_deals.json")
    with open(p_deals_path, "r", encoding="utf-8") as f:
        p_deals = json.load(f) if os.path.isfile(p_deals_path) else []
    val_random_deals = make_random_deals(20, seed_start=88000)
    eval_suite = p_deals + val_random_deals

    bc_train_path = os.path.join(data_dir, "bc_train_samples.pt")
    bc_val_path = os.path.join(data_dir, "bc_val_samples.pt")
    bc_train_raw = torch.load(bc_train_path, weights_only=False) if os.path.isfile(bc_train_path) else []
    bc_val_raw = torch.load(bc_val_path, weights_only=False) if os.path.isfile(bc_val_path) else []

    def _to_bc_tensors(raw: list[dict]) -> list[tuple]:
        return [
            (
                torch.tensor(s["state_vec"], dtype=torch.float32),
                torch.tensor(s["action_vecs"], dtype=torch.float32),
                torch.tensor([s["target_idx"]], dtype=torch.long),
            )
            for s in raw
        ]

    bc_train_tensors = _to_bc_tensors(bc_train_raw)
    bc_val_tensors = _to_bc_tensors(bc_val_raw)

    net = SplitActionValueNet(STATE_DIM, ACTION_DIM, hidden1=96, hidden2=48, dropout=0.15)
    net.load_state_dict(torch.load(bc_ckpt, weights_only=True))
    theta_bc = [p.detach().clone() for p in net.parameters()]
    net.export_to_json(cur_json, name="q_net_sp_cur")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2e-3)
    replay_buf: collections.deque = collections.deque(maxlen=18000)
    opp_snapshots: list[str] = [best_json]

    print("=== Initial Gate Check (BC warm-start vs HEUR & BC_val) ===", flush=True)
    init_bc_top1 = _eval_bc_top1(net, bc_val_tensors)
    init_vs_heur = evaluate_matchup(best_json, "heuristic", eval_suite, workers=args.workers)
    best_combo_score = init_vs_heur["net_pts"]  # vs_BC is 0 for BC itself
    print(
        f"Init BC: val_bc_top1={init_bc_top1*100:.2f}% | vs_HEUR ({init_vs_heur['games']}g): "
        f"{init_vs_heur['a_pts']}:{init_vs_heur['b_pts']} ({init_vs_heur['net_pts']:+d}, "
        f"win {init_vs_heur['win_rate']*100:.1f}%) p50={init_vs_heur['p50_ms']:.1f}ms",
        flush=True,
    )

    pairs_per_gen = max(2, args.games_per_gen // 2)

    for gen in range(1, args.generations + 1):
        t_gen = time.perf_counter()
        frac = (gen - 1) / max(1, args.generations - 1)
        temp = 0.16 - 0.10 * frac
        eps = 0.04 - 0.03 * frac

        net.export_to_json(cur_json, name=f"q_net_gen{gen}")
        tasks = []
        for p_idx in range(pairs_per_gen):
            pair_seed = args.seed * 10000 + gen * 1000 + p_idx
            r_pick = random.random()
            if r_pick < 0.45:
                opp_kind, opp_path = "heuristic", None
            elif r_pick < 0.85:
                opp_kind, opp_path = "qnet", bc_json
            else:
                opp_kind, opp_path = "qnet", random.choice(opp_snapshots)
            tasks.append((pair_seed, cur_json, opp_kind, opp_path, temp, eps))

        with mp.Pool(processes=args.workers) as pool:
            pair_results = pool.map(_worker_exit_pair, tasks)

        learner_wins = 0
        opp_wins = 0
        ties = 0
        added = 0
        for win_side, traj in pair_results:
            if win_side > 0:
                learner_wins += 1
            elif win_side < 0:
                opp_wins += 1
            else:
                ties += 1
            for sv, avs, cidx, w, mag in traj:
                replay_buf.append(
                    (
                        torch.tensor(sv, dtype=torch.float32),
                        torch.tensor(avs, dtype=torch.float32),
                        torch.tensor([cidx], dtype=torch.long),
                        float(w),
                        torch.tensor(mag, dtype=torch.float32),
                    )
                )
                added += 1

        buf_list = list(replay_buf)
        n_buf = len(buf_list)
        net.train()
        exit_sum = 0.0
        dmc_sum = 0.0
        step_cnt = 0

        for ep in range(args.epochs_per_gen):
            order = list(range(n_buf))
            random.shuffle(order)
            for start in range(0, n_buf, args.batch_size):
                b_idx = order[start : start + args.batch_size]
                if not b_idx:
                    continue
                opt.zero_grad()

                l_exit_acc = torch.tensor(0.0)
                w_sum = 0.0
                l_dmc_acc = torch.tensor(0.0)

                for i in b_idx:
                    sv, avs, cidx, w, mag = buf_list[i]
                    scores = net.score_candidates(sv, avs)
                    ce = F.cross_entropy((scores / 0.5).unsqueeze(0), cidx)
                    l_exit_acc = l_exit_acc + w * ce
                    w_sum += w
                    q_ch = scores[cidx.squeeze(0)]
                    l_dmc_acc = l_dmc_acc + F.smooth_l1_loss(q_ch, mag, beta=1.0)

                l_exit = l_exit_acc / max(1e-6, w_sum)
                l_dmc = l_dmc_acc / len(b_idx)

                # Parameter anchoring to Stage 1 BC weights (zero data-overfitting risk)
                l_anchor = torch.tensor(0.0)
                n_params = 0
                for p, p0 in zip(net.parameters(), theta_bc):
                    l_anchor = l_anchor + torch.sum((p - p0) ** 2)
                    n_params += p.numel()
                l_anchor = l_anchor / max(1, n_params)

                # Light BC train minibatch regularizer
                l_bc = torch.tensor(0.0)
                if bc_train_tensors and args.bc_reg > 0.0:
                    bc_b = random.sample(bc_train_tensors, min(12, len(bc_train_tensors)))
                    for st_b, act_b, tgt_b in bc_b:
                        sc_b = net.score_candidates(st_b, act_b)
                        l_bc = l_bc + F.cross_entropy((sc_b / 0.5).unsqueeze(0), tgt_b)
                    l_bc = l_bc / len(bc_b)

                loss = (
                    l_exit
                    + args.dmc_reg * l_dmc
                    + args.anchor_reg * l_anchor
                    + args.bc_reg * l_bc
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()

                exit_sum += float(l_exit.item())
                dmc_sum += float(l_dmc.item())
                step_cnt += 1

        # Evaluate candidate
        cand_json = os.path.join(ckpt_dir, f"sp_gen{gen}.json")
        net.export_to_json(cand_json, name=f"q_net_sp_g{gen}")

        val_bc_top1 = _eval_bc_top1(net, bc_val_tensors)
        vs_bc = evaluate_matchup(cand_json, bc_json, eval_suite, workers=args.workers)
        vs_heur = evaluate_matchup(cand_json, "heuristic", eval_suite, workers=args.workers)
        combo = vs_heur["net_pts"] + vs_bc["net_pts"]

        promoted = False
        vs_best_str = ""
        if combo > best_combo_score and vs_heur["net_pts"] > 0:
            vs_best = evaluate_matchup(cand_json, best_json, eval_suite, workers=args.workers)
            vs_best_str = f" | vs_BEST: {vs_best['a_pts']}:{vs_best['b_pts']} ({vs_best['net_pts']:+d})"
            if vs_best["net_pts"] >= 0:
                best_combo_score = combo
                shutil.copy2(cand_json, best_json)
                torch.save(net.state_dict(), best_ckpt)
                opp_snapshots.append(cand_json)
                opp_snapshots = opp_snapshots[-4:]
                promoted = True

        dt = time.perf_counter() - t_gen
        print(
            f"[Gen {gen}/{args.generations}] ({dt:.1f}s) pairs(W/L/T)={learner_wins}/{opp_wins}/{ties} "
            f"+{added} steps (buf={n_buf}) | exit={exit_sum/max(1,step_cnt):.4f} "
            f"dmc={dmc_sum/max(1,step_cnt):.4f} val_bc_top1={val_bc_top1*100:.1f}%\n"
            f"  vs_BC: {vs_bc['a_pts']}:{vs_bc['b_pts']} ({vs_bc['net_pts']:+d}, win {vs_bc['win_rate']*100:.1f}%) | "
            f"vs_HEUR: {vs_heur['a_pts']}:{vs_heur['b_pts']} ({vs_heur['net_pts']:+d}, win {vs_heur['win_rate']*100:.1f}%) "
            f"combo={combo:+d} p50={vs_heur['p50_ms']:.1f}ms p95={vs_heur['p95_ms']:.1f}ms"
            f"{vs_best_str} -> {'PROMOTED' if promoted else 'kept best'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
