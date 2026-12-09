#!/usr/bin/env python3
"""Launch the five closed-loop benchmark experiments (main.py, tail_holdout organisation)."""

from __future__ import annotations

import argparse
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
TEN_X_BASELINE = {
    "two-sided-kink": 10000,
    "radial-kink": 10000,
    "tail-kink": 10000,
    "hysteretic-lab": 50000,
    "cantilever_beam_2d": 10000,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=list(ALL_CASES), choices=ALL_CASES)
    parser.add_argument("--stages", type=int, default=4, help="Number of closed-loop refinement rounds (default: 4).")
    parser.add_argument("--replicates", type=int, default=10, help="Number of independent replicates per case (default: 10).")
    parser.add_argument("--replicate-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument(
        "--with-10x-baseline",
        action="store_true",
        help="Also run the 10x unconditional random baseline (10,000 labels; 50,000 for hysteretic-lab).",
    )
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--out-root", type=Path, default=Path("results/benchmarks"))
    parser.add_argument("--dry-run", action="store_true", help="Invoke main.py with --dry-run to inspect resolved budgets.")
    args = parser.parse_args(argv)

    out_root = args.out_root if args.out_root.is_absolute() else REPO_ROOT / args.out_root
    for case in args.cases:
        cmd = [
            sys.executable,
            "main.py",
            case,
            "--organisation", "tail_holdout",
            "--stages", str(args.stages),
            "--replicates", str(args.replicates),
            "--replicate-start", str(args.replicate_start),
            "--seed", str(args.seed),
            "--out", str(out_root / case),
        ]
        if args.with_10x_baseline:
            cmd.extend(["--baselines", str(TEN_X_BASELINE[case])])
        if args.no_checkpoints:
            cmd.append("--no-checkpoints")
        if args.dry_run:
            cmd.append("--dry-run")
        print(f"\n=== Benchmark: {case} ===", flush=True)
        print("$ " + shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
