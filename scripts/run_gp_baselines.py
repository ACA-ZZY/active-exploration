#!/usr/bin/env python3
"""Launch Gaussian process active learning baselines (MF-AL, AK-SS, BSS) and native endpoint scoring."""

from __future__ import annotations

import argparse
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
GP_NATIVE_FOUR_CASES = (
    "two-sided-kink",
    "radial-kink",
    "tail-kink",
    "cantilever_beam_2d",
)
METHODS = ("MF-AL", "AK-SS", "BSS")


def _parse_blocks(spec: str) -> list[int]:
    blocks: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            blocks.extend(range(int(lo), int(hi) + 1))
        else:
            blocks.append(int(part))
    if not blocks:
        raise ValueError(f"empty block specification: {spec!r}")
    return sorted(set(blocks))


def _bench_env() -> dict[str, str]:
    env = os.environ.copy()
    bench = str(REPO_ROOT / "benchmarks")
    env["PYTHONPATH"] = bench if not env.get("PYTHONPATH") else bench + os.pathsep + env["PYTHONPATH"]
    return env


def _run(cmd: list[str], *, env: dict[str, str], dry_run: bool) -> None:
    print("$ " + shlex.join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["MF-AL"], choices=METHODS)
    parser.add_argument("--cases", nargs="+", default=list(ALL_CASES), choices=ALL_CASES)
    parser.add_argument("--blocks", default="0-9", help="Block indices or ranges, e.g. '0', '0-9' (default: 0-9).")
    parser.add_argument("--root-seed", type=int, default=2026090701)
    parser.add_argument("--shared-root", type=Path, default=Path("results/comparisons"), help="Root containing paired blocks for MF-AL.")
    parser.add_argument("--out-root", type=Path, default=Path("results/gp_baselines"))
    parser.add_argument("--additional-budget", type=int, default=50000, help="Additional HF query cap (default: 50000).")
    parser.add_argument("--timeout-seconds", type=float, default=86400.0)
    parser.add_argument("--akss-python", type=Path, default=Path(sys.executable), help="Python interpreter in the isolated OpenTURNS/otak environment.")
    parser.add_argument("--matlab", type=Path, help="Path to MATLAB executable (required for BSS).")
    parser.add_argument("--skip-eval", action="store_true", help="Skip external_adapters.evaluate_native after running.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)

    blocks = _parse_blocks(args.blocks)
    shared_root = args.shared_root if args.shared_root.is_absolute() else REPO_ROOT / args.shared_root
    out_root = args.out_root if args.out_root.is_absolute() else REPO_ROOT / args.out_root
    env = _bench_env()

    if not args.dry_run:
        if "AK-SS" in args.methods and not (REPO_ROOT / "benchmarks/third_party/otak").is_dir():
            raise SystemExit("AK-SS requires m-balesdent/otak (commit 15fa3a6) under benchmarks/third_party/otak.")
        if "BSS" in args.methods:
            if args.matlab is None or not args.matlab.is_file():
                raise SystemExit("BSS requires --matlab /path/to/matlab.")
            if not (REPO_ROOT / "benchmarks/third_party/bss").is_dir():
                raise SystemExit("BSS requires kriging/contrib-bss (commit 574e083) under benchmarks/third_party/bss.")

    for method in args.methods:
        for case in args.cases:
            if method in ("AK-SS", "BSS") and case not in GP_NATIVE_FOUR_CASES:
                print(f"Skipping {method} on {case} (adapter supports {', '.join(GP_NATIVE_FOUR_CASES)}).", flush=True)
                continue
            for block in blocks:
                run_dir = out_root / method.lower() / case / f"block_{block:03d}"
                print(f"\n=== {method} | {case} | block {block} ===", flush=True)
                if method == "MF-AL":
                    shared_block = shared_root / case / f"block_{block:03d}"
                    if not args.dry_run and not (shared_block / "request.json").is_file():
                        raise SystemExit(
                            f"Missing shared block at {shared_block}. Run scripts/run_comparisons.py first."
                        )
                    cmd = [
                        sys.executable,
                        "-m", "external_adapters.mf_al",
                        case,
                        "--block", str(block),
                        "--shared-block", str(shared_block),
                        "--out", str(run_dir),
                        "--additional-budget", str(args.additional_budget),
                        "--timeout-seconds", str(args.timeout_seconds),
                    ]
                    eval_py = sys.executable
                elif method == "AK-SS":
                    cmd = [
                        str(args.akss_python),
                        "-m", "external_adapters.otak_runner",
                        case,
                        "--block", str(block),
                        "--root-seed", str(args.root_seed),
                        "--out", str(run_dir),
                        "--timeout-seconds", str(args.timeout_seconds),
                    ]
                    eval_py = str(args.akss_python)
                else:
                    matlab_arg = str(args.matlab) if args.matlab is not None else "/path/to/matlab"
                    cmd = [
                        sys.executable,
                        "-m", "external_adapters.bss_cases.runner",
                        case,
                        "--block", str(block),
                        "--root-seed", str(args.root_seed),
                        "--hf-budget", str(args.additional_budget),
                        "--out", str(run_dir),
                        "--matlab", matlab_arg,
                        "--timeout-seconds", str(args.timeout_seconds),
                    ]
                    eval_py = sys.executable

                _run(cmd, env=env, dry_run=args.dry_run)

                if not args.skip_eval:
                    eval_cmd = [
                        eval_py,
                        "-m", "external_adapters.evaluate_native",
                        case,
                        "--method", method,
                        "--run-dir", str(run_dir),
                    ]
                    if method == "BSS":
                        eval_cmd.extend(["--matlab", str(args.matlab) if args.matlab is not None else "/path/to/matlab"])
                    _run(eval_cmd, env=env, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
