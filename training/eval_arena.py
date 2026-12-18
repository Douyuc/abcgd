"""Mirrored-deal evaluation arena comparing two Guandan AI agents."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.cards import FULL_DECK_CARDS, SEATS, sort_hand
from guandan_ai.nn_eval import PurePythonQNet, load_qnet
from scripts.simulate_match import (
    GreedyBaselineAgent,
    StrategicAgentWrapper,
    simulate_single_game,
)


def _resolve_model_path(spec: str) -> str | None:
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root_dir, "guandan_ai", "models")
    if spec == "bc":
        return os.path.join(models_dir, "q_net_bc.json")
    if spec == "best":
        return os.path.join(models_dir, "q_net_best.json")
    if spec in ("heuristic", "greedy"):
        return None
    return spec


class _TimedAgent:
    """Thin wrapper measuring per-/act wall-clock latency."""

    def __init__(self, inner: object, latencies: list[float]) -> None:
        self.inner = inner
        self.latencies = latencies

    def act(self, req: dict) -> dict:
        t0 = time.perf_counter()
        resp = self.inner.act(req)
        self.latencies.append((time.perf_counter() - t0) * 1000.0)
        return resp


_DANKS_CACHE: dict[str, object] = {}


def _is_danks_spec(spec: str) -> bool:
    low = spec.lower()
    return low.startswith("danks:") or low.endswith(".pt") or low.endswith(".pth")


def _get_danks_base(spec: str):
    agent = _DANKS_CACHE.get(spec)
    if agent is None:
        from guandan_ai.danks_adapter import DanKSPolicyAgent

        agent = DanKSPolicyAgent(spec)
        _DANKS_CACHE[spec] = agent
    return agent


def _build_agent(spec: str, qnet: PurePythonQNet | None, enable_pimc: bool, latencies: list[float]):
    if spec == "greedy":
        return GreedyBaselineAgent()
    if _is_danks_spec(spec):
        inner = _get_danks_base(spec).clone_fresh()
        return _TimedAgent(inner, latencies)
    inner = StrategicAgentWrapper(
        time_budget_sec=0.55,
        enable_pimc=enable_pimc,
        qnet=qnet,
    )
    return _TimedAgent(inner, latencies)


def _worker_eval_pair(task: tuple) -> dict:
    deal_idx, deal, spec_a, spec_b, enable_pimc = task
    qnet_a = (
        load_qnet(_resolve_model_path(spec_a))
        if spec_a not in ("heuristic", "greedy") and not _is_danks_spec(spec_a)
        else None
    )
    qnet_b = (
        load_qnet(_resolve_model_path(spec_b))
        if spec_b not in ("heuristic", "greedy") and not _is_danks_spec(spec_b)
        else None
    )

    lat_a: list[float] = []
    lat_b: list[float] = []

    ih = deal.get("initialHands")
    seed = int(deal.get("seed") or (10000 + deal_idx))

    # Game 1: A sits SN, B sits WE
    ag1 = {
        "S": _build_agent(spec_a, qnet_a, enable_pimc, lat_a),
        "N": _build_agent(spec_a, qnet_a, enable_pimc, lat_a),
        "E": _build_agent(spec_b, qnet_b, enable_pimc, lat_b),
        "W": _build_agent(spec_b, qnet_b, enable_pimc, lat_b),
    }
    r1 = simulate_single_game(ag1, game_no=deal_idx * 2 + 1, seed=seed, initial_hands=ih)
    a1, b1 = r1["sn_score"], r1["we_score"]

    # Game 2 (mirrored): A sits WE, B sits SN
    ag2 = {
        "S": _build_agent(spec_b, qnet_b, enable_pimc, lat_b),
        "N": _build_agent(spec_b, qnet_b, enable_pimc, lat_b),
        "E": _build_agent(spec_a, qnet_a, enable_pimc, lat_a),
        "W": _build_agent(spec_a, qnet_a, enable_pimc, lat_a),
    }
    r2 = simulate_single_game(ag2, game_no=deal_idx * 2 + 2, seed=seed, initial_hands=ih)
    a2, b2 = r2["we_score"], r2["sn_score"]

    return {
        "a_pts": a1 + a2,
        "b_pts": b1 + b2,
        "a_diffs": [a1 - b1, a2 - b2],
        "a_wins": (1 if a1 > 0 else 0) + (1 if a2 > 0 else 0),
        "b_wins": (1 if b1 > 0 else 0) + (1 if b2 > 0 else 0),
        "a_viol": r1["violations"]["SN"] + r2["violations"]["WE"],
        "b_viol": r1["violations"]["WE"] + r2["violations"]["SN"],
        "lat_a": lat_a,
        "lat_b": lat_b,
    }


def evaluate_matchup(
    spec_a: str,
    spec_b: str,
    deals: list[dict],
    workers: int = 4,
    enable_pimc: bool = False,
    verbose: bool = False,
) -> dict:
    """Evaluate spec_a vs spec_b across mirrored pairs of `deals`."""
    tasks = [(i, d, spec_a, spec_b, enable_pimc) for i, d in enumerate(deals)]
    total = len(tasks)
    t_start = time.perf_counter()
    results = []
    if verbose:
        print(
            f"[Arena] Starting {total} mirrored deals ({total * 2} games) | "
            f"A={spec_a} vs B={spec_b} | workers={workers}",
            flush=True,
        )

    def _handle_result(r: dict, idx: int) -> None:
        results.append(r)
        if not verbose:
            return
        step = max(1, total // 10)
        if idx <= 3 or idx % step == 0 or idx == total:
            a_so_far = sum(x["a_pts"] for x in results)
            b_so_far = sum(x["b_pts"] for x in results)
            v_so_far = sum(x["a_viol"] for x in results)
            print(
                f"  [Arena {idx:3d}/{total}] deals done ({idx * 2} games) | "
                f"Score {a_so_far}:{b_so_far} | viol={v_so_far} | "
                f"elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

    if workers > 1 and total > 1:
        with mp.Pool(processes=min(workers, total)) as pool:
            for idx, r in enumerate(pool.imap_unordered(_worker_eval_pair, tasks), 1):
                _handle_result(r, idx)
    else:
        for idx, t in enumerate(tasks, 1):
            _handle_result(_worker_eval_pair(t), idx)

    a_pts = sum(r["a_pts"] for r in results)
    b_pts = sum(r["b_pts"] for r in results)
    a_wins = sum(r["a_wins"] for r in results)
    b_wins = sum(r["b_wins"] for r in results)
    a_viol = sum(r["a_viol"] for r in results)
    b_viol = sum(r["b_viol"] for r in results)
    diffs = Counter(d for r in results for d in r["a_diffs"])
    lat_a = sorted(x for r in results for x in r["lat_a"])
    n_games = len(deals) * 2

    return {
        "spec_a": spec_a,
        "spec_b": spec_b,
        "games": n_games,
        "pairs": len(deals),
        "a_pts": a_pts,
        "b_pts": b_pts,
        "net_pts": a_pts - b_pts,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "win_rate": a_wins / max(1, n_games),
        "a_viol": a_viol,
        "b_viol": b_viol,
        "diff_dist": dict(sorted(diffs.items())),
        "p50_ms": statistics.median(lat_a) if lat_a else 0.0,
        "p95_ms": lat_a[int(0.95 * len(lat_a))] if lat_a else 0.0,
        "max_ms": lat_a[-1] if lat_a else 0.0,
    }


def make_random_deals(count: int, seed_start: int = 90000) -> list[dict]:
    deals: list[dict] = []
    for i in range(count):
        sd = seed_start + i
        rng = random.Random(sd)
        deck = list(FULL_DECK_CARDS)
        rng.shuffle(deck)
        deals.append(
            {
                "gameId": f"RAND-{sd}",
                "seed": sd,
                "initialHands": {
                    "S": sort_hand(deck[0:27]),
                    "E": sort_hand(deck[27:54]),
                    "N": sort_hand(deck[54:81]),
                    "W": sort_hand(deck[81:108]),
                },
            }
        )
    return deals


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirrored Guandan evaluation arena.")
    parser.add_argument("--agent-a", default="best", help="heuristic | greedy | bc | best | /path/to/model.json")
    parser.add_argument("--agent-b", default="heuristic", help="Opponent agent spec")
    parser.add_argument("--platform-deals", action="store_true", help="Include platform_deals.json")
    parser.add_argument("--random-deals", type=int, default=30, help="Number of random mirrored deals")
    parser.add_argument("--seed-start", type=int, default=77000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pimc", action="store_true", help="Enable endgame PIMC during eval")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p_path = os.path.join(root_dir, "training", "data", "platform_deals.json")

    if args.platform_deals and os.path.isfile(p_path):
        with open(p_path, "r", encoding="utf-8") as f:
            p_deals = json.load(f)
        t0 = time.perf_counter()
        res_p = evaluate_matchup(
            args.agent_a, args.agent_b, p_deals, workers=args.workers, enable_pimc=args.pimc, verbose=True
        )
        print(f"\n[Platform Deals ({res_p['games']} mirrored games, {time.perf_counter()-t0:.1f}s)]")
        print(f"  {args.agent_a} vs {args.agent_b}: {res_p['a_pts']} : {res_p['b_pts']} (net {res_p['net_pts']:+d}, win {res_p['win_rate']*100:.1f}%)")
        print(f"  Diff dist: {res_p['diff_dist']}, viol=({res_p['a_viol']},{res_p['b_viol']})")
        print(f"  Latency ({args.agent_a}): p50={res_p['p50_ms']:.1f}ms p95={res_p['p95_ms']:.1f}ms max={res_p['max_ms']:.1f}ms")

    if args.random_deals > 0:
        r_deals = make_random_deals(args.random_deals, seed_start=args.seed_start)
        t0 = time.perf_counter()
        res_r = evaluate_matchup(
            args.agent_a, args.agent_b, r_deals, workers=args.workers, enable_pimc=args.pimc, verbose=True
        )
        print(f"\n[Random Deals ({res_r['games']} mirrored games, {time.perf_counter()-t0:.1f}s)]")
        print(f"  {args.agent_a} vs {args.agent_b}: {res_r['a_pts']} : {res_r['b_pts']} (net {res_r['net_pts']:+d}, win {res_r['win_rate']*100:.1f}%)")
        print(f"  Diff dist: {res_r['diff_dist']}, viol=({res_r['a_viol']},{res_r['b_viol']})")
        print(f"  Latency ({args.agent_a}): p50={res_r['p50_ms']:.1f}ms p95={res_r['p95_ms']:.1f}ms max={res_r['max_ms']:.1f}ms")


if __name__ == "__main__":
    main()
