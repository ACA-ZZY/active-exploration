#!/usr/bin/env python3
"""Launch 3D slope initial-surrogate ablation experiments (slope/scripts/train_proxy.py).

Experiment groups:
  - modules:    architecture module ablation (M0 complete, M1 no decoder spatial attention,
                M2 FS global average pooling, M3 all valid displacement components without OHEM)
  - two-stage:  training-schedule comparison on M0 (two-stage 50 + 3 epochs vs single-stage 53 + 0 epochs)
  - all:        both modules and two-stage
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SLOPE_ROOT = REPO_ROOT / "slope"
VARIANTS = ("M0", "M1", "M2", "M3")
GROUPS = ("modules", "two-stage", "all")


def _slope_env() -> dict[str, str]:
    env = os.environ.copy()
    src = str(SLOPE_ROOT / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else src + os.pathsep + env["PYTHONPATH"]
    return env


def _expand_groups(experiment: str) -> tuple[str, ...]:
    if experiment == "all":
        return ("modules", "two-stage")
    return (experiment,)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="modules", choices=GROUPS)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS),
        choices=VARIANTS,
        help="Variant subset for --experiment modules/all (default: M0 M1 M2 M3).",
    )
    parser.add_argument("--config", default="configs/proxy_ablation.yaml")
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        help="Optional 1-based fold subset (default: all 10 folds).",
    )
    parser.add_argument("--device", default="cuda:0", help="Device for training (default: cuda:0).")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/ablations"))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)

    env = _slope_env()

    def _run_slope(label: str, variant: str, *, epochs: int, branch_epochs: int, subdir: str) -> None:
        out_dir = args.output_root / subdir
        cmd = [
            sys.executable,
            "scripts/train_proxy.py",
            "--config", args.config,
            "--variant", variant,
            "--epochs", str(epochs),
            "--branch-finetune-epochs", str(branch_epochs),
            "--device", args.device,
            "--output-root", str(out_dir),
        ]
        if args.folds:
            cmd.extend(["--folds", *(str(f) for f in args.folds)])
        print(f"\n=== Ablation: {label} ===", flush=True)
        print("$ " + shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=SLOPE_ROOT, env=env, check=True)

    for group in _expand_groups(args.experiment):
        if group == "modules":
            for variant in args.variants:
                _run_slope(f"modules/{variant}", variant, epochs=50, branch_epochs=3, subdir=f"modules/{variant}")
        elif group == "two-stage":
            _run_slope("two-stage/two_stage_50_plus_3", "M0", epochs=50, branch_epochs=3, subdir="two_stage/two_stage_50_3")
            _run_slope("two-stage/single_stage_53", "M0", epochs=53, branch_epochs=0, subdir="two_stage/single_stage_53")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
