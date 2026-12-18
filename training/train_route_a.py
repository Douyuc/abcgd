"""Route A: 48-game 5-fold CV comparison + low-dim LinearResidual fitting + mirrored (1+4)-ES tuning."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.features import ACTION_DIM, CROSS_PAIRS, STATE_DIM
from training.dataset import (
    DEFAULT_EXPORT_ZIPS,
    extract_baseline_imitation_samples,
    extract_unique_deals,
    load_games_from_exports,
    split_kfold_by_seed,
)
from training.eval_arena import evaluate_matchup, make_random_deals
from training.model import LinearResidualScorer, SplitActionValueNet


def _to_tensors(samples: list[dict]) -> list[tuple]:
    return [
        (
            torch.tensor(s["state_vec"], dtype=torch.float32),
            torch.tensor(s["action_vecs"], dtype=torch.float32),
            torch.tensor([s["target_idx"]], dtype=torch.long),
            bool(s["is_leading"]),
            bool(s["is_pass"]),
        )
        for s in samples
    ]


def _eval_model(net: torch.nn.Module, val_t: list[tuple], temp: float = 0.5) -> dict:
    net.eval()
    loss_sum = 0.0
    top1 = 0
    top3 = 0
    follow_cnt = 0
    pred_pass = 0
    true_pass = 0
    with torch.no_grad():
        for st, acts, tgt, is_lead, is_p in val_t:
            sc = net.score_candidates(st, acts)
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
                if is_p:
                    true_pass += 1
    n = max(1, len(val_t))
    return {
        "loss": loss_sum / n,
        "top1": top1 / n,
        "top3": top3 / n,
        "pred_pass": pred_pass / max(1, follow_cnt),
        "true_pass": true_pass / max(1, follow_cnt),
    }


def _eval_heuristic_baseline(val_t: list[tuple]) -> dict:
    """Evaluate repaired heuristic (action_vec[78] == heur_rank == 0, [76] == heur_score/10)."""
    top1 = 0
    top3 = 0
    follow_cnt = 0
    pred_pass = 0
    true_pass = 0
    for _, acts, tgt, is_lead, is_p in val_t:
        h_scores = acts[:, 76]
        order = torch.argsort(h_scores, descending=True).tolist()
        t_idx = int(tgt.item())
        if order[0] == t_idx:
            top1 += 1
        if t_idx in order[:3]:
            top3 += 1
        if not is_lead:
            follow_cnt += 1
            if order[0] == 0:
                pred_pass += 1
            if is_p:
                true_pass += 1
    n = max(1, len(val_t))
    return {
        "top1": top1 / n,
        "top3": top3 / n,
        "pred_pass": pred_pass / max(1, follow_cnt),
        "true_pass": true_pass / max(1, follow_cnt),
    }


def _train_linear(
    train_t: list[tuple],
    val_t: list[tuple] | None = None,
    epochs: int = 35,
    lr: float = 0.04,
    wd: float = 1e-2,
    temp: float = 0.5,
    batch_size: int = 48,
) -> tuple[LinearResidualScorer, dict]:
    net = LinearResidualScorer(ACTION_DIM, CROSS_PAIRS)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-3)
    best_state = copy.deepcopy(net.state_dict())
    best_val = {"loss": 9e9, "top1": 0.0}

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
                best_state = copy.deepcopy(net.state_dict())

    if val_t is not None:
        net.load_state_dict(best_state)
        best_val = _eval_model(net, val_t, temp)
    else:
        best_val = _eval_model(net, train_t, temp)
    return net, best_val


def _train_small_mlp(
    train_t: list[tuple],
    val_t: list[tuple],
    epochs: int = 35,
    lr: float = 1.2e-3,
    wd: float = 1e-2,
    temp: float = 0.5,
    batch_size: int = 32,
) -> tuple[SplitActionValueNet, dict]:
    net = SplitActionValueNet(STATE_DIM, ACTION_DIM, hidden1=48, hidden2=24, dropout=0.35)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    best_state = copy.deepcopy(net.state_dict())
    best_val = {"loss": 9e9, "top1": 0.0}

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
        vm = _eval_model(net, val_t, temp)
        if (vm["top1"] - 0.1 * vm["loss"]) > (best_val["top1"] - 0.1 * best_val["loss"]):
            best_val = vm
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    return net, _eval_model(net, val_t, temp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A: 68-game 5-fold CV + LinearResidual ES calibration.")
    parser.add_argument("--exports", nargs="+", default=DEFAULT_EXPORT_ZIPS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--es-gens", type=int, default=8)
    parser.add_argument("--es-pop", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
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
    deals_39 = extract_unique_deals(games)
    deals_39_path = os.path.join(data_dir, "platform_deals_39.json")
    with open(deals_39_path, "w", encoding="utf-8") as f:
        json.dump(deals_39, f)
    # Also update platform_deals.json so eval_arena.py --platform-deals uses all unique deals
    with open(os.path.join(data_dir, "platform_deals.json"), "w", encoding="utf-8") as f:
        json.dump(deals_39, f)

    samples = extract_baseline_imitation_samples(games, max_cands=28)
    print(
        f"Loaded {len(games)} games -> {len(deals_39)} unique deals | "
        f"Extracted {len(samples)} non-trivial Baseline steps in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Stage A1: 5-fold Seed-Grouped Cross-Validation
    print("\n=== Stage A1: 5-Fold Seed-Grouped CV (Heuristic vs LinearResidual vs SmallMLP) ===", flush=True)
    folds = split_kfold_by_seed(samples, k=5)
    cv_heur, cv_lin, cv_mlp = [], [], []

    for fi, (tr_raw, va_raw) in enumerate(folds, 1):
        tr_t = _to_tensors(tr_raw)
        va_t = _to_tensors(va_raw)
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

    # Fit full LinearResidualScorer -> q_net_bc68.json
    all_t = _to_tensors(samples)
    bc_lin, bc_metrics = _train_linear(all_t, val_t=None, epochs=30, lr=0.04, wd=1e-2)
    bc68_json = os.path.join(models_dir, "q_net_bc68.json")
    bc_lin.export_to_json(bc68_json, name="linear_bc68")
    best_json = os.path.join(models_dir, "q_net_best.json")
    shutil.copy2(bc68_json, best_json)
    print(
        f"\nFitted full {len(games)}-game LinearResidual -> {bc68_json} "
        f"(train Top-1={bc_metrics['top1']*100:.2f}%, Top-3={bc_metrics['top3']*100:.2f}%, Pass={bc_metrics['pred_pass']*100:.1f}%)",
        flush=True,
    )

    # Check Stage A1 arena performance of bc68 before Stage A2 ES tuning
    es_deals = deals_39 + make_random_deals(1, seed_start=61000)
    init_vs_heur = evaluate_matchup(bc68_json, "heuristic", es_deals, workers=args.workers)
    print(
        f"Init bc68 vs heuristic ({init_vs_heur['games']}g): "
        f"{init_vs_heur['a_pts']}:{init_vs_heur['b_pts']} ({init_vs_heur['net_pts']:+d}, "
        f"win {init_vs_heur['win_rate']*100:.1f}%) p50={init_vs_heur['p50_ms']:.1f}ms p95={init_vs_heur['p95_ms']:.1f}ms",
        flush=True,
    )

    # Stage A2: (1+4)-ES mirrored evolutionary calibration with sign-sanity constraints
    print("\n=== Stage A2: Mirrored (1+4)-ES Calibration on 80 Mirrored Games ===", flush=True)
    with open(bc68_json, "r", encoding="utf-8") as f:
        bc68_dict = json.load(f)

    def _flatten(d: dict) -> list[float]:
        return list(d["w_a"]) + list(d["w_cross"]) + [float(d["pass_bias"])]

    def _clamp_sanity_weights(vec: list[float]) -> list[float]:
        """Enforce tactical sign-sanity bounds so ES noise never inverts critical features."""
        out = list(vec)
        out[62] = min(0.0, out[62])   # pass_urg <= 0
        out[82] = min(0.0, out[82])   # zombie_pass_risk <= 0
        out[80] = min(0.0, out[80])   # splits_larger_bomb <= 0
        out[61] = min(0.0, out[61])   # bomb_waste <= 0
        out[55] = max(0.0, out[55])   # blocks_1c_max >= 0
        out[76] = max(0.30, out[76])  # heur_score >= 0.30
        return out

    def _unflatten(vec: list[float], base_d: dict, name: str) -> dict:
        na = len(base_d["w_a"])
        nc = len(base_d["w_cross"])
        out = copy.deepcopy(base_d)
        out["name"] = name
        out["w_a"] = [round(float(x), 6) for x in vec[:na]]
        out["w_cross"] = [round(float(x), 6) for x in vec[na : na + nc]]
        out["pass_bias"] = round(float(vec[na + nc]), 6)
        return out

    w0 = _clamp_sanity_weights(_flatten(bc68_dict))
    w_best = list(w0)
    bc68_top1_ref = bc_metrics["top1"]

    def _score_candidate(vec: list[float], cand_name: str, eval_deals: list[dict]) -> tuple[float, dict, dict, float]:
        vec = _clamp_sanity_weights(vec)
        tmp_path = os.path.join(ckpt_dir, f"{cand_name}.json")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(_unflatten(vec, bc68_dict, cand_name), f, separators=(",", ":"))
        cand_net = LinearResidualScorer.from_json(tmp_path)
        top1_now = _eval_model(cand_net, all_t)["top1"]
        vh = evaluate_matchup(tmp_path, "heuristic", eval_deals, workers=args.workers)
        vb = evaluate_matchup(tmp_path, bc68_json, eval_deals, workers=args.workers)
        l2_anchor = sum((a - b) ** 2 for a, b in zip(vec, w0)) / len(w0)
        bc_drop_pen = max(0.0, (bc68_top1_ref - top1_now - 0.03) * 400.0)
        both_pos_bonus = 10.0 if (vh["net_pts"] > 0 and vb["net_pts"] > 0) else 0.0
        neg_pen = 0.5 * min(0, vh["net_pts"]) + 0.5 * min(0, vb["net_pts"])
        obj = vh["net_pts"] + 0.8 * vb["net_pts"] + both_pos_bonus + neg_pen - 8.0 * l2_anchor - bc_drop_pen
        return obj, vh, vb, top1_now

    best_obj, best_vh, best_vb, best_top1 = _score_candidate(w_best, "es_init", es_deals)
    print(
        f"  ES Init: obj={best_obj:.2f} | vs_HEUR={best_vh['a_pts']}:{best_vh['b_pts']} ({best_vh['net_pts']:+d}) "
        f"| vs_BC68={best_vb['a_pts']}:{best_vb['b_pts']} ({best_vb['net_pts']:+d}) | bc68_top1={best_top1*100:.1f}%",
        flush=True,
    )

    rng_es = random.Random(args.seed + 7)
    for gen in range(1, args.es_gens + 1):
        t_g = time.perf_counter()
        frac = (gen - 1) / max(1, args.es_gens - 1)
        sigma = 0.08 - 0.05 * frac
        gen_best_cand = None

        for p_i in range(args.es_pop):
            cand_vec = _clamp_sanity_weights([v + rng_es.gauss(0.0, sigma) for v in w_best])
            cand_vec[-1] = w_best[-1] + rng_es.gauss(0.0, sigma * 1.5)
            obj, vh, vb, t1 = _score_candidate(cand_vec, f"es_g{gen}_p{p_i}", es_deals)
            if gen_best_cand is None or obj > gen_best_cand[0]:
                gen_best_cand = (obj, cand_vec, vh, vb, t1)

        obj, cand_vec, vh, vb, t1 = gen_best_cand
        improved = obj > best_obj
        if improved:
            w_best = _clamp_sanity_weights(cand_vec)
            best_obj = obj
            with open(best_json, "w", encoding="utf-8") as f:
                json.dump(_unflatten(w_best, bc68_dict, f"linear_v4_es_g{gen}"), f, separators=(",", ":"))

        print(
            f"  [ES Gen {gen:02d}/{args.es_gens}] ({time.perf_counter()-t_g:.1f}s) "
            f"obj={obj:.2f} vs_HEUR={vh['a_pts']}:{vh['b_pts']} ({vh['net_pts']:+d}) "
            f"vs_BC68={vb['a_pts']}:{vb['b_pts']} ({vb['net_pts']:+d}) "
            f"top1={t1*100:.1f}% -> {'PROMOTED' if improved else 'kept'}",
            flush=True,
        )

    # Final unseen validation check on 35 new random deals + 39 platform deals = 148 mirrored games
    print(f"\n=== Final {(len(deals_39)+35)*2}-Game Verification ({len(deals_39)} Platform Deals + 35 Unseen Random Deals) ===", flush=True)
    unseen_35 = make_random_deals(35, seed_start=99000)
    for label, dset in [(f"Platform {len(deals_39)} Deals ({len(deals_39)*2}g)", deals_39), ("Unseen 35 Deals (70g)", unseen_35)]:
        vh = evaluate_matchup(best_json, "heuristic", dset, workers=args.workers)
        vb = evaluate_matchup(best_json, bc68_json, dset, workers=args.workers)
        print(
            f"  {label}: best vs HEUR = {vh['a_pts']}:{vh['b_pts']} ({vh['net_pts']:+d}, win {vh['win_rate']*100:.1f}%, p50={vh['p50_ms']:.1f}ms, p95={vh['p95_ms']:.1f}ms) | "
            f"best vs BC68 = {vb['a_pts']}:{vb['b_pts']} ({vb['net_pts']:+d}, win {vb['win_rate']*100:.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
