"""CLI entrypoint to run a single Guandan AI instance process."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guandan_ai.server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Guandan AI competition instance.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, required=True, help="Listening port (e.g. 8001)")
    parser.add_argument("--name", default="instance-A", help="Instance name for logs")
    parser.add_argument("--budget", type=float, default=1.05, help="Per-act search time budget in seconds")
    parser.add_argument("--no-pimc", action="store_true", help="Disable PIMC endgame search")
    parser.add_argument("--model", default=None, help="Path to Q-net JSON weights (auto-detects default if omitted)")
    parser.add_argument("--no-nn", action="store_true", help="Disable neural Q-net and force pure heuristic")
    parser.add_argument("--log-file", default=None, help="Optional log file path")
    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        instance_name=args.name,
        time_budget_sec=args.budget,
        enable_pimc=not args.no_pimc,
        log_file=args.log_file,
        model_path=args.model,
        disable_nn=args.no_nn,
    )


if __name__ == "__main__":
    main()
