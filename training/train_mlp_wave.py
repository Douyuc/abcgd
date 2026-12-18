"""Train SmallRegMLP(48->24) on all merged exports + sweep pass_bias on mirrored arena."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.features import ACTION_DIM, STATE_DIM
from guandan_ai.nn_eval import PurePythonEnsembleQNet, PurePythonQNet, load_qnet
from training.dataset import (
    DEFAULT_EXPORT_ZIPS,
    extract_baseline_imitation_samples,
    extract_unique_deals,
    load_games_from_exports,
    split_kfold_by_seed,
)
from training.eval_arena import evaluate_matchup, make_random_deals
from training.model import SplitActionValueNet
from training.train_route_a import (
    _eval_heuristic_baseline,
    _eval_model,
    _to_tensors,
    _train_linear,
    _train_small_mlp,
)


def _split_85_15_by_seed(samples: list[dict], split_seed: int = 123) -> tuple[list[dict], list[dict]]:
    by_seed: dict = {}
    for s in samples:
        by_seed.setdefault(s.get("seed", s.get("game_id", "")), []).append(s)
    keys = sorted(by_seed.keys(), key=str)
    rng = random.Random(split_seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * 0.15)))
    val_keys = set(keys[:n_val])
    tr, va = [], []
    for k in keys:
        (va if k in val_keys else tr).extend(by_seed[k])
    return tr, va


def _train_small_mlp_track_epoch(
    train_t: list[tuple],
    val_t: list[tuple] | None,
    epochs: int = 35,
    lr: float = 1.2e-3,
    wd: float = 1.5e-2,
    temp: float = 0.5,
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[SplitActionValueNet, dict, int]:
    random.seed(seed)
    torch.manual_seed(seed)
    net = SplitActionValueNet(STATE_DIM, ACTION_DIM, hidden1=48, hidden2=24, dropout=0.35)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    best_state = copy.deepcopy(net.state_dict())
    best_val = {"loss": 9e9, "top1": 0.0}
    best_ep = epochs

    for ep in range(1, epochs + 1):
        net.train()
        order = list(range(len(train_t)))
        random.shuffle(order)
        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            opt.zero_grad()
            loss_acc = torch.tensor(0.0)
            for idx in b_idx:
                st, acts, tgt, _, _ = train_t[idx]
                sc = net.score_candidates(st, acts)
                loss_acc = loss_acc + F.cross_entropy((sc / temp).unsqueeze(0), tgt)
            (loss_acc / len(b_idx)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        if val_t is not None:
            vm = _eval_model(net, val_t, temp)
            if (vm["top1"] - 0.1 * vm["loss"]) > (best_val["top1"] - 0.1 * best_val["loss"]):
                best_val = vm
                best_ep = ep
                best_state = copy.deepcopy(net.state_dict())

    if val_t is not None:
        net.load_state_dict(best_state)
        return net, _eval_model(net, val_t, temp), best_ep
    return net, _eval_model(net, train_t, temp), epochs


def _eval_follow_pass_rate(qnet_path: str, samples: list[dict]) -> float:
    qnet = load_qnet(qnet_path)
    follow_cnt = 0
    pred_pass = 0
    for s in samples:
        if s["is_leading"]:
            continue
        follow_cnt += 1
        scores = qnet.score_batch(s["state_vec"], s["action_vecs"])
        if max(range(len(scores)), key=lambda i: scores[i]) == 0:
            pred_pass += 1
    return pred_pass / max(1, follow_cnt)


def _eval_ensemble_val(nets: list[SplitActionValueNet], val_t: list[tuple], temp: float = 0.5) -> dict:
    for n in nets:
        n.eval()
    loss_sum = 0.0
    top1 = 0
    top3 = 0
    follow_cnt = 0
    pred_pass = 0
    with torch.no_grad():
        for st, acts, tgt, is_lead, _ in val_t:
            sc = sum(n.score_candidates(st, acts) for n in nets) / len(nets)
            loss_sum += float(F.cross_entropy((sc / temp).unsqueeze(0), tgt).item())
            order = torch.argsort(sc, descending=True).tolist()
            t_idx = int(tgt.item())
            if order[0] == t_idx:
                top1 += 1
            if t_idx in order[:3]:
                top3 += 1
            if not is_lead:
                follow_cnt += 1
                if order[0] == 0:
                    pred_pass += 1
    n_tot = max(1, len(val_t))
    return {
        "loss": loss_sum / n_tot,
        "top1": top1 / n_tot,
        "top3": top3 / n_tot,
        "pred_pass": pred_pass / max(1, follow_cnt),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmallRegMLP(48->24) Ensemble + sweep pass_bias.")
    parser.add_argument("--exports", nargs="+", default=DEFAULT_EXPORT_ZIPS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", type=str, default="v6")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ensemble-seeds", type=int, default=3)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root_dir, "training", "data")
    ckpt_dir = os.path.join(root_dir, "training", "checkpoints")
    models_dir = os.path.join(root_dir, "guandan_ai", "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    t0 = time.perf_counter()
    games = load_games_from_exports(args.exports)
    deals = extract_unique_deals(games)
    n_games = len(games)
    n_deals = len(deals)
    with open(os.path.join(data_dir, f"platform_deals_{n_deals}.json"), "w", encoding="utf-8") as f:
        json.dump(deals, f)
    with open(os.path.join(data_dir, "platform_deals.json"), "w", encoding="utf-8") as f:
        json.dump(deals, f)

    samples = extract_baseline_imitation_samples(games, max_cands=28)
    print(
        f"Loaded {n_games} games -> {n_deals} unique deals | "
        f"Extracted {len(samples)} non-trivial Baseline steps in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 1. 5-Fold Seed-Grouped CV
    print("\n=== Stage 1: 5-Fold Seed-Grouped CV (Heuristic vs LinearResidual vs SmallRegMLP) ===", flush=True)
    folds = split_kfold_by_seed(samples, k=5)
    cv_heur, cv_lin, cv_mlp = [], [], []
    for fi, (tr_raw, va_raw) in enumerate(folds, 1):
        tr_t, va_t = _to_tensors(tr_raw), _to_tensors(va_raw)
        hm = _eval_heuristic_baseline(va_t)
        _, lm = _train_linear(tr_t, va_t)
        _, mm = _train_small_mlp(tr_t, va_t)
        cv_heur.append(hm)
        cv_lin.append(lm)
        cv_mlp.append(mm)
        print(
            f"  Fold {fi}/5 (val={len(va_t)}): "
            f"HEUR top1={hm['top1']*100:.1f}% pass={hm['pred_pass']*100:.1f}% | "
            f"LIN top1={lm['top1']*100:.1f}% loss={lm['loss']:.3f} pass={lm['pred_pass']*100:.1f}% | "
            f"MLP top1={mm['top1']*100:.1f}% loss={mm['loss']:.3f} pass={mm['pred_pass']*100:.1f}% "
            f"(true pass={hm['true_pass']*100:.1f}%)",
            flush=True,
        )

    def _avg(lst: list[dict], key: str) -> float:
        return statistics.mean(x[key] for x in lst)

    print(
        f"\n[5-Fold Mean]\n"
        f"  Repaired Heuristic : Top-1={_avg(cv_heur,'top1')*100:.2f}%, Top-3={_avg(cv_heur,'top3')*100:.2f}%, Pass={_avg(cv_heur,'pred_pass')*100:.1f}%\n"
        f"  LinearResidual(111): Top-1={_avg(cv_lin,'top1')*100:.2f}%, Top-3={_avg(cv_lin,'top3')*100:.2f}%, Loss={_avg(cv_lin,'loss'):.4f}, Pass={_avg(cv_lin,'pred_pass')*100:.1f}%\n"
        f"  SmallRegMLP(48->24): Top-1={_avg(cv_mlp,'top1')*100:.2f}%, Top-3={_avg(cv_mlp,'top3')*100:.2f}%, Loss={_avg(cv_mlp,'loss'):.4f}, Pass={_avg(cv_mlp,'pred_pass')*100:.1f}%\n"
        f"  Baseline Ground Truth Pass Rate: {_avg(cv_heur,'true_pass')*100:.1f}%",
        flush=True,
    )

    # 2. Fit LinearResidual sparring reference
    all_t = _to_tensors(samples)
    bc_lin, bc_metrics = _train_linear(all_t, val_t=None, epochs=30, lr=0.04, wd=1e-2)
    bc_json = os.path.join(models_dir, f"q_net_bc{n_games}.json")
    bc_lin.export_to_json(bc_json, name=f"linear_bc{n_games}")
    print(
        f"\nFitted {n_games}-game LinearResidual -> {bc_json} "
        f"(train Top-1={bc_metrics['top1']*100:.2f}%, Pass={bc_metrics['pred_pass']*100:.1f}%)",
        flush=True,
    )

    # 3. Multi-seed 85/15 split for SmallRegMLP(48->24) Ensemble epoch/seed selection
    n_ens = max(1, args.ensemble_seeds)
    print(f"\n=== Stage 2: {n_ens}-Seed Validation Selection & Ensemble on 85/15 Split ===", flush=True)
    tr_85, va_15 = _split_85_15_by_seed(samples, split_seed=args.seed + 81)
    tr_85_t, va_15_t = _to_tensors(tr_85), _to_tensors(va_15)
    seed_results = []
    val_nets: list[SplitActionValueNet] = []
    for s_idx in range(1, n_ens + 1):
        sd = args.seed + (s_idx - 1) * 101
        vnet, vm, bep = _train_small_mlp_track_epoch(
            tr_85_t, va_15_t, epochs=35, lr=1.2e-3, wd=1.5e-2, temp=0.5, batch_size=32, seed=sd
        )
        obj_v = vm["top1"] - 0.1 * vm["loss"]
        seed_results.append((obj_v, sd, bep, vm))
        val_nets.append(vnet)
        print(
            f"  Seed {s_idx}/{n_ens} (seed={sd}): best_ep={bep:02d} val_top1={vm['top1']*100:.2f}% "
            f"val_top3={vm['top3']*100:.2f}% val_loss={vm['loss']:.4f} val_pass={vm['pred_pass']*100:.1f}%",
            flush=True,
        )
    ens_vm = _eval_ensemble_val(val_nets, va_15_t)
    print(
        f"  {n_ens}-Seed Ensemble Val: top1={ens_vm['top1']*100:.2f}% "
        f"top3={ens_vm['top3']*100:.2f}% loss={ens_vm['loss']:.4f} pass={ens_vm['pred_pass']*100:.1f}%",
        flush=True,
    )

    if n_ens == 1:
        _, best_seed, best_ep, _ = seed_results[0]
        fit_epochs = max(12, min(32, best_ep))
        full_mlp, full_m, _ = _train_small_mlp_track_epoch(
            all_t, val_t=None, epochs=fit_epochs, lr=1.2e-3, wd=1.5e-2, temp=0.5, batch_size=32, seed=best_seed
        )
        mlp_json = os.path.join(models_dir, f"q_net_mlp{n_games}.json")
        full_mlp.export_to_json(mlp_json, name=f"mlp_{args.tag}_bc{n_games}")
        model_prefix = f"mlp_{args.tag}_bc{n_games}"
        print(
            f"Exported {mlp_json} (train Top-1={full_m['top1']*100:.2f}%, Top-3={full_m['top3']*100:.2f}%, Pass={full_m['pred_pass']*100:.1f}%)",
            flush=True,
        )
    else:
        sub_models = []
        for s_idx, (_, sd, bep, _) in enumerate(seed_results, 1):
            fit_ep = max(12, min(32, bep))
            full_mlp, full_m, _ = _train_small_mlp_track_epoch(
                all_t, val_t=None, epochs=fit_ep, lr=1.2e-3, wd=1.5e-2, temp=0.5, batch_size=32, seed=sd
            )
            tmp_sub = os.path.join(ckpt_dir, f"sub_mlp_{args.tag}_{n_games}_s{s_idx}.json")
            full_mlp.export_to_json(tmp_sub, name=f"sub_{s_idx}")
            with open(tmp_sub, "r", encoding="utf-8") as f:
                sub_models.append(json.load(f))
            print(
                f"  Fitted Full Seed {s_idx}/{n_ens} (seed={sd}, ep={fit_ep}): "
                f"train_top1={full_m['top1']*100:.2f}% train_pass={full_m['pred_pass']*100:.1f}%",
                flush=True,
            )
        mlp_json = os.path.join(models_dir, f"q_net_mlp{n_games}_ens.json")
        model_prefix = f"mlp_ens_{args.tag}_bc{n_games}"
        ens_payload = {
            "model_type": "mlp_ensemble",
            "name": model_prefix,
            "pass_bias": 0.0,
            "models": sub_models,
        }
        with open(mlp_json, "w", encoding="utf-8") as f:
            json.dump(ens_payload, f, separators=(",", ":"))
        print(f"Exported {n_ens}-seed ensemble -> {mlp_json}", flush=True)

    # 4. Sweep pass_bias on mirrored platform deals
    print(f"\n=== Stage 3: pass_bias Sweep on {n_deals*2} Mirrored Platform Games ===", flush=True)
    with open(mlp_json, "r", encoding="utf-8") as f:
        base_payload = json.load(f)

    pb_grid = [0.0, -0.10, -0.20, -0.30]
    best_cand = None
    best_json = os.path.join(models_dir, "q_net_best.json")
    for pb in pb_grid:
        pb_label = f"pb{int(round(abs(pb) * 100)):02d}" if pb < 0 else "pb00"
        cand_name = f"{model_prefix}_{pb_label}"
        payload = copy.deepcopy(base_payload)
        payload["name"] = cand_name
        payload["pass_bias"] = pb
        tmp_path = os.path.join(ckpt_dir, f"{cand_name}.json")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

        train_pass = _eval_follow_pass_rate(tmp_path, samples)
        vh = evaluate_matchup(tmp_path, "heuristic", deals, workers=args.workers)
        vb = evaluate_matchup(tmp_path, bc_json, deals, workers=args.workers)
        comb = vh["net_pts"] + vb["net_pts"]
        pass_dist = abs(train_pass - _avg(cv_heur, "true_pass"))
        rank_key = (comb, -pass_dist, vh["win_rate"] + vb["win_rate"])
        print(
            f"  pass_bias={pb:+.2f} ({cand_name}): train_pass={train_pass*100:.1f}% | "
            f"vs_HEUR={vh['a_pts']}:{vh['b_pts']} ({vh['net_pts']:+d}, win {vh['win_rate']*100:.1f}%) | "
            f"vs_BC{n_games}={vb['a_pts']}:{vb['b_pts']} ({vb['net_pts']:+d}, win {vb['win_rate']*100:.1f}%) | "
            f"comb={comb:+d} p50={vh['p50_ms']:.1f}ms p95={vh['p95_ms']:.1f}ms",
            flush=True,
        )
        if best_cand is None or rank_key > best_cand[0]:
            best_cand = (rank_key, pb, cand_name, tmp_path, payload)

    _, win_pb, win_name, _, win_payload = best_cand
    with open(best_json, "w", encoding="utf-8") as f:
        json.dump(win_payload, f, separators=(",", ":"))
    print(f"\nPromoted {win_name} (pass_bias={win_pb:+.2f}) -> {best_json}", flush=True)

    # 5. Final Unseen 35 Deals (70g) verification
    unseen_35 = make_random_deals(35, seed_start=99000)
    vh_u = evaluate_matchup(best_json, "heuristic", unseen_35, workers=args.workers)
    vb_u = evaluate_matchup(best_json, bc_json, unseen_35, workers=args.workers)
    print(
        f"\n=== Final Unseen 35 Deals (70g) Verification ===\n"
        f"  best vs HEUR    = {vh_u['a_pts']}:{vh_u['b_pts']} ({vh_u['net_pts']:+d}, win {vh_u['win_rate']*100:.1f}%, p50={vh_u['p50_ms']:.1f}ms, p95={vh_u['p95_ms']:.1f}ms)\n"
        f"  best vs BC{n_games}    = {vb_u['a_pts']}:{vb_u['b_pts']} ({vb_u['net_pts']:+d}, win {vb_u['win_rate']*100:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
