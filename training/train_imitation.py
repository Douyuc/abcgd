"""Stage 1: Supervised Behavior Cloning (imitation learning) on Platform Baseline decisions."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.features import ACTION_DIM, STATE_DIM
from training.dataset import (
    DEFAULT_EXPORT_ZIP,
    extract_baseline_imitation_samples,
    extract_unique_deals,
    load_games_from_exports,
    split_by_seed,
)
from training.model import SplitActionValueNet


def _evaluate(net: SplitActionValueNet, samples: list[dict], temp: float) -> dict:
    net.eval()
    total_loss = 0.0
    top1 = 0
    top3 = 0
    pred_pass = 0
    true_pass = 0
    follow_cnt = 0

    with torch.no_grad():
        for s in samples:
            st = torch.tensor(s["state_vec"], dtype=torch.float32)
            acts = torch.tensor(s["action_vecs"], dtype=torch.float32)
            tgt = s["target_idx"]
            scores = net.score_candidates(st, acts)
            loss = F.cross_entropy((scores / temp).unsqueeze(0), torch.tensor([tgt]))
            total_loss += float(loss.item())

            order = torch.argsort(scores, descending=True).tolist()
            if order[0] == tgt:
                top1 += 1
            if tgt in order[:3]:
                top3 += 1
            if not s["is_leading"]:
                follow_cnt += 1
                if order[0] == 0:
                    pred_pass += 1
                if s["is_pass"]:
                    true_pass += 1

    n = max(1, len(samples))
    return {
        "loss": total_loss / n,
        "top1": top1 / n,
        "top3": top3 / n,
        "pred_pass_rate": pred_pass / max(1, follow_cnt),
        "true_pass_rate": true_pass / max(1, follow_cnt),
        "n": len(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Behavior Cloning Q-net.")
    parser.add_argument(
        "--exports",
        nargs="+",
        default=[DEFAULT_EXPORT_ZIP],
        help="One or more platform export .zip or matches.json files",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-3)
    parser.add_argument("--temp", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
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
    deals = extract_unique_deals(games)
    deals_path = os.path.join(data_dir, "platform_deals.json")
    with open(deals_path, "w", encoding="utf-8") as f:
        json.dump(deals, f)
    print(f"Loaded {len(games)} games -> {len(deals)} unique deals saved to {deals_path}", flush=True)

    samples = extract_baseline_imitation_samples(games, max_cands=28)
    train_samples, val_samples = split_by_seed(samples, val_ratio=0.2)
    print(
        f"Extracted {len(samples)} non-trivial Baseline steps "
        f"(train={len(train_samples)}, val={len(val_samples)}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Save train/val tensor caches for Stage 2 BC regularization and monitoring
    torch.save(samples, os.path.join(data_dir, "bc_samples.pt"))
    torch.save(train_samples, os.path.join(data_dir, "bc_train_samples.pt"))
    torch.save(val_samples, os.path.join(data_dir, "bc_val_samples.pt"))

    # Pre-tensorize for fast epochs
    train_tensors = [
        (
            torch.tensor(s["state_vec"], dtype=torch.float32),
            torch.tensor(s["action_vecs"], dtype=torch.float32),
            torch.tensor([s["target_idx"]], dtype=torch.long),
        )
        for s in train_samples
    ]

    net = SplitActionValueNet(STATE_DIM, ACTION_DIM, hidden1=96, hidden2=48, dropout=0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    best_score = -1e9
    best_metrics: dict = {}
    ckpt_path = os.path.join(ckpt_dir, "bc_best.pt")
    json_path = os.path.join(models_dir, "q_net_bc.json")

    for ep in range(1, args.epochs + 1):
        net.train()
        order = list(range(len(train_tensors)))
        random.shuffle(order)

        ep_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start : start + args.batch_size]
            opt.zero_grad()
            batch_loss = torch.tensor(0.0)
            for idx in batch_idx:
                st, acts, tgt = train_tensors[idx]
                scores = net.score_candidates(st, acts)
                loss = F.cross_entropy((scores / args.temp).unsqueeze(0), tgt)
                batch_loss = batch_loss + loss
            batch_loss = batch_loss / len(batch_idx)
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(batch_loss.item()) * len(batch_idx)

        sched.step()
        val_m = _evaluate(net, val_samples, args.temp)
        # Prioritize high Top-1 accuracy with low validation loss
        sel_score = val_m["top1"] - 0.15 * val_m["loss"]
        if sel_score > best_score:
            best_score = sel_score
            best_metrics = dict(val_m)
            best_metrics["epoch"] = ep
            torch.save(net.state_dict(), ckpt_path)
            net.export_to_json(json_path, name="q_net_bc")

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            tr_m = _evaluate(net, train_samples[:200], args.temp)
            print(
                f"Epoch {ep:02d}/{args.epochs} | train_loss={ep_loss/len(train_tensors):.4f} "
                f"tr_top1={tr_m['top1']*100:.1f}% | val_loss={val_m['loss']:.4f} "
                f"val_top1={val_m['top1']*100:.1f}% val_top3={val_m['top3']*100:.1f}% "
                f"pass={val_m['pred_pass_rate']*100:.1f}% (true {val_m['true_pass_rate']*100:.1f}%)",
                flush=True,
            )

    # Reload best and evaluate full train/val
    net.load_state_dict(torch.load(ckpt_path, weights_only=True))
    final_tr = _evaluate(net, train_samples, args.temp)
    final_val = _evaluate(net, val_samples, args.temp)
    print(
        f"\n[Stage 1 Complete] Best epoch={best_metrics['epoch']} -> saved {json_path}\n"
        f"  Train Top-1: {final_tr['top1']*100:.2f}%, Top-3: {final_tr['top3']*100:.2f}%, Loss: {final_tr['loss']:.4f}\n"
        f"  Val   Top-1: {final_val['top1']*100:.2f}%, Top-3: {final_val['top3']*100:.2f}%, Loss: {final_val['loss']:.4f}\n"
        f"  Val Pass Rate: {final_val['pred_pass_rate']*100:.1f}% (Baseline Ground Truth: {final_val['true_pass_rate']*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
