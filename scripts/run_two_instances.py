"""Launch two completely separate OS processes (different ports, no shared memory)."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Start two independent Guandan AI OS processes.")
    parser.add_argument("--port-a", type=int, default=8000, help="Port for Instance A")
    parser.add_argument("--port-b", type=int, default=8001, help="Port for Instance B")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--budget", type=float, default=1.05, help="Per-act time budget (s)")
    parser.add_argument("--log-dir", default="logs", help="Directory for instance log files")
    args = parser.parse_args()

    if args.port_a == args.port_b:
        raise SystemExit("Error: Instance A and Instance B must use different ports.")

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runner = os.path.join(root_dir, "scripts", "run_instance.py")
    os.makedirs(os.path.join(root_dir, args.log_dir), exist_ok=True)

    proc_a = subprocess.Popen(
        [
            sys.executable,
            runner,
            "--host",
            args.host,
            "--port",
            str(args.port_a),
            "--name",
            "instance-A",
            "--budget",
            str(args.budget),
            "--log-file",
            os.path.join(root_dir, args.log_dir, "instance_a.log"),
        ]
    )
    proc_b = subprocess.Popen(
        [
            sys.executable,
            runner,
            "--host",
            args.host,
            "--port",
            str(args.port_b),
            "--name",
            "instance-B",
            "--budget",
            str(args.budget),
            "--log-file",
            os.path.join(root_dir, args.log_dir, "instance_b.log"),
        ]
    )

    print(
        f"Started two independent processes: instance-A (pid={proc_a.pid}, port={args.port_a}), "
        f"instance-B (pid={proc_b.pid}, port={args.port_b})"
    )

    def shutdown(signum, frame):
        for p in (proc_a, proc_b):
            if p.poll() is None:
                p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        while proc_a.poll() is None and proc_b.poll() is None:
            time.sleep(0.5)
    finally:
        for p in (proc_a, proc_b):
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
