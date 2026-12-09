#!/usr/bin/env python3
"""Quick paired demonstration: RAND-Replay vs OURS-C with common tail evaluation.

Designed as a fast end-to-end verification of the paired comparison runner and
post-hoc evaluation on a single benchmark block (default: two-sided-kink, block 0).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_CASES = (
    "two-sided-kink",
    "radial-kink",
    "tail-kink",
    "hysteretic-lab",
    "cantilever_beam_2d",
)
DEFAULT_METHODS = ("RAND-Replay", "OURS-C")


def _bench_env() -> dict[str, str]:
    env = os.environ.copy()
    bench = str(REPO_ROOT / "benchmarks")
    env["PYTHONPATH"] = bench if not env.get("PYTHONPATH") else bench + os.pathsep + env["PYTHONPATH"]
    return env


def _run(cmd: list[str], *, env: dict[str, str], dry_run: bool) -> None:
    print("$ " + shlex.join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def _print_summary(eval_path: Path) -> None:
    rows = json.loads(eval_path.read_text(encoding="utf-8"))
    if not rows:
        print("No evaluation rows found.")
        return
    print("\n=== Common Tail Evaluation Summary ===")
    header = f"{'Method':<24s} {'Round':>5s} {'E_tail':>10s} {'e_5':>10s} {'delta_q':>10s} {'rho_b5':>10s}"
    print(header)
    print("-" * len(header))
    for row in rows:
        rho_b5 = row.get("spearman_b5")
        rho_str = "null" if rho_b5 is None else f"{float(rho_b5):10.4f}"
        print(
            f"{row['method']:<24s} {int(row['round']):>5d} "
            f"{float(row['E_tail']):>10.5f} {float(row['e5']):>10.5f} "
            f"{float(row['delta_q']):>10.5f} {rho_str:>10s}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="two-sided-kink", choices=ALL_CASES)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--root-seed", type=int, default=2026090701)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results/quick_demo"))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)

    block_dir = (args.out if args.out.is_absolute() else REPO_ROOT / args.out) / args.case / f"block_{args.block:03d}"
    env = _bench_env()

    compare_cmd = [
        sys.executable,
        "compare.py",
        args.case,
        "--block", str(args.block),
        "--root-seed", str(args.root_seed),
        "--device", args.device,
        "--out", str(block_dir),
        "--methods", *args.methods,
    ]
    eval_cmd = [
        sys.executable,
        "-m", "uncertainty_benchmark.posthoc_evaluation",
        args.case,
        "--block-dir", str(block_dir),
        "--device", args.device,
        "--all-metrics",
    ]
    _run(compare_cmd, env=env, dry_run=args.dry_run)
    _run(eval_cmd, env=env, dry_run=args.dry_run)
    if not args.dry_run:
        _print_summary(block_dir / "tail_evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
