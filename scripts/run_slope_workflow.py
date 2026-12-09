#!/usr/bin/env python3
"""Launch the 3D random-field slope reliability workflow (slope/scripts/*).

Stages:
  - train:              10-fold dual-branch 3D convolutional surrogate joint + branch training (train_proxy.py)
  - predict:            dual-branch 3D convolutional surrogate inference on one voxel volume (predict_proxy.py)
  - fit-ged:            conditional GED spline calibration (fit_conditional_ged.py)
  - pfail:              conditional failure probability estimation (apply_conditional_pfail.py)
  - slip-body:          3D sliding-body reconstruction (build_slip_body.py)
  - convert-checkpoint: convert a legacy full-model .pt file to state-dict format
  - all:                run train -> fit-ged -> pfail -> slip-body (or predict -> pfail with --use-released-weights)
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
STAGES = ("train", "predict", "fit-ged", "pfail", "slip-body", "convert-checkpoint", "all")


def _slope_env() -> dict[str, str]:
    env = os.environ.copy()
    src = str(SLOPE_ROOT / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else src + os.pathsep + env["PYTHONPATH"]
    return env


def _run(cmd: list[str], *, env: dict[str, str], dry_run: bool) -> None:
    print("$ " + shlex.join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=SLOPE_ROOT, env=env, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=STAGES)
    parser.add_argument(
        "--use-released-weights",
        action="store_true",
        help="Use released fold-1 slope surrogate checkpoint and conditional GED parameters under slope/weights/.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variant", default="M0", choices=["M0", "M1", "M2", "M3"], help="Architecture ablation variant for train stage (default: M0).")
    parser.add_argument("--folds", nargs="+", type=int, help="Optional 1-based fold subset for train stage.")
    parser.add_argument("--train-config", default="configs/proxy_train.yaml")
    parser.add_argument("--ged-config", default="configs/conditional_ged.yaml")
    parser.add_argument("--sus-config", default="configs/surrogate_sus.yaml")
    parser.add_argument("--slip-config", default="configs/slip_body.yaml")
    parser.add_argument("--checkpoint", help="Checkpoint path relative to slope/ (or absolute).")
    parser.add_argument("--input", help="Input .npy volume for predict_proxy.py.")
    parser.add_argument("--candidate-file", help="Candidate CSV/XLSX for apply_conditional_pfail.py.")
    parser.add_argument("--fold-dir", help="Optional fold directory override for fit_conditional_ged.py.")
    parser.add_argument("--output-dir", help="Optional output directory override.")
    parser.add_argument("--fos-min", type=float, default=0.5)
    parser.add_argument("--fos-max", type=float, default=3.5)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)

    env = _slope_env()
    if args.stage == "all":
        plan = ["predict", "pfail"] if args.use_released_weights else ["train", "fit-ged", "pfail", "slip-body"]
    else:
        plan = [args.stage]

    for stage in plan:
        print(f"\n=== Slope stage: {stage} ===", flush=True)
        if stage == "train":
            cmd = [
                sys.executable,
                "scripts/train_proxy.py",
                "--config", args.train_config,
                "--variant", args.variant,
                "--device", args.device,
            ]
            if args.folds:
                cmd.extend(["--folds", *(str(f) for f in args.folds)])
            if args.output_dir:
                cmd.extend(["--output-root", args.output_dir])
        elif stage == "predict":
            if not args.input and not args.dry_run:
                raise SystemExit("Stage 'predict' requires --input <path-to-volume.npy>.")
            ckpt = args.checkpoint or (
                "weights/kfold/refinement/fold_1/fold_1UCN.pt"
                if args.use_released_weights
                else "outputs/kfold/fold_1/fold_1UCN_state_dict.pt"
            )
            cmd = [
                sys.executable,
                "scripts/predict_proxy.py",
                "--checkpoint", ckpt,
                "--input", args.input or "<input-volume.npy>",
                "--output", args.output_dir or "outputs/predictions",
                "--device", args.device,
            ]
            if args.use_released_weights and args.checkpoint is None:
                cmd.extend(["--legacy-pickle", "--fos-min", str(args.fos_min), "--fos-max", str(args.fos_max)])
        elif stage == "fit-ged":
            cmd = [sys.executable, "scripts/fit_conditional_ged.py", "--config", args.ged_config]
            if args.fold_dir:
                cmd.extend(["--fold-dir", args.fold_dir])
            if args.output_dir:
                cmd.extend(["--output-dir", args.output_dir])
        elif stage == "pfail":
            cmd = [sys.executable, "scripts/apply_conditional_pfail.py", "--config", args.sus_config]
            if args.use_released_weights:
                cmd.extend(["--conditional-ged-dir", "weights/conditional_ged"])
            if args.candidate_file:
                cmd.extend(["--candidate-file", args.candidate_file])
            if args.output_dir:
                cmd.extend(["--output", args.output_dir])
        elif stage == "slip-body":
            cmd = [sys.executable, "scripts/build_slip_body.py", "--config", args.slip_config]
        elif stage == "convert-checkpoint":
            ckpt = args.checkpoint or "weights/kfold/refinement/fold_1/fold_1UCN.pt"
            out = args.output_dir or "outputs/fold_1_state_dict.pt"
            cmd = [
                sys.executable,
                "scripts/convert_legacy_checkpoint.py",
                "--input", ckpt,
                "--output", out,
                "--device", args.device,
                "--fos-min", str(args.fos_min),
                "--fos-max", str(args.fos_max),
            ]
        else:
            raise ValueError(f"unknown stage: {stage}")
        _run(cmd, env=env, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
