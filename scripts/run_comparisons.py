#!/usr/bin/env python3
"""Launch paired fixed-budget learning comparisons (compare.py) and common post-hoc evaluation.

Runs compare.py across the selected cases and seed blocks, evaluates all saved checkpoints
with uncertainty_benchmark.posthoc_evaluation --all-metrics, and aggregates summary statistics
plus paired exact two-sided sign tests with Holm correction (RAND-Replay vs OURS-C).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_CASES = (
    "two-sided-kink",
    "radial-kink",
    "tail-kink",
    "hysteretic-lab",
    "cantilever_beam_2d",
)
BUILTIN_METHODS = (
    "RAND-Replay",
    "OURS-C",
    "NN-QBC-Var-M5",
    "QBC-LCB-k2",
    "MC-Dropout-Var-T30",
    "DIR-LDS-FDS",
)
LCMD_METHOD = "LCMD-TP-kgrad-sketch512"
ALL_METHODS = BUILTIN_METHODS + (LCMD_METHOD,)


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


def _aggregate_results(out_root: Path, cases: list[str], blocks: list[int]) -> None:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    from uncertainty_benchmark.posthoc_evaluation import paired_sign_test_holm

    summary_rows: list[dict[str, object]] = []
    paired_diffs: dict[str, list[float]] = {}

    for case in cases:
        by_method_round: dict[tuple[str, int], list[dict[str, object]]] = {}
        final_by_block: dict[int, dict[str, float]] = {}
        max_round = 0
        for block in blocks:
            eval_file = out_root / case / f"block_{block:03d}" / "tail_evaluation.json"
            if not eval_file.is_file():
                continue
            rows = json.loads(eval_file.read_text(encoding="utf-8"))
            for row in rows:
                rnd = int(row["round"])
                max_round = max(max_round, rnd)
                by_method_round.setdefault((str(row["method"]), rnd), []).append(row)
        for block in blocks:
            eval_file = out_root / case / f"block_{block:03d}" / "tail_evaluation.json"
            if not eval_file.is_file():
                continue
            for row in json.loads(eval_file.read_text(encoding="utf-8")):
                if int(row["round"]) == max_round:
                    final_by_block.setdefault(block, {})[str(row["method"])] = float(row["E_tail"])

        for (method, rnd), rows in sorted(by_method_round.items()):
            et = np.array([float(r["E_tail"]) for r in rows], dtype=float)
            e5 = np.array([float(r["e5"]) for r in rows], dtype=float)
            dq = np.array([float(r["delta_q"]) for r in rows], dtype=float)
            ddof = 1 if len(rows) > 1 else 0
            summary_rows.append({
                "case": case,
                "method": method,
                "round": rnd,
                "n_blocks": len(rows),
                "E_tail_mean": float(et.mean()),
                "E_tail_sd": float(et.std(ddof=ddof)),
                "e5_mean": float(e5.mean()),
                "e5_sd": float(e5.std(ddof=ddof)),
                "delta_q_mean": float(dq.mean()),
                "delta_q_sd": float(dq.std(ddof=ddof)),
            })

        diffs = [
            vals["RAND-Replay"] - vals["OURS-C"]
            for vals in final_by_block.values()
            if "RAND-Replay" in vals and "OURS-C" in vals
        ]
        if diffs:
            paired_diffs[case] = diffs

    if summary_rows:
        out_csv = out_root / "summary_by_method.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Wrote {out_csv}")

    if paired_diffs:
        sign_res = paired_sign_test_holm(paired_diffs)
        out_json = out_root / "paired_sign_test_holm.json"
        out_json.write_text(json.dumps(sign_res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_json}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=list(ALL_CASES), choices=ALL_CASES)
    parser.add_argument("--blocks", default="0-9", help="Block indices or ranges, e.g. '0', '0-9', '0,2,4' (default: 0-9).")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, help="Explicit method subset (defaults to all available methods).")
    parser.add_argument("--include-lcmd", action="store_true", help="Include LCMD-TP-kgrad-sketch512 (requires benchmarks/third_party/bmdal_reg).")
    parser.add_argument("--root-seed", type=int, default=2026090701)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-root", type=Path, default=Path("results/comparisons"))
    parser.add_argument("--skip-eval", action="store_true", help="Skip posthoc_evaluation after running compare.py.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)

    blocks = _parse_blocks(args.blocks)
    bmdal_present = (REPO_ROOT / "benchmarks/third_party/bmdal_reg").is_dir()
    if args.methods is not None:
        methods = list(args.methods)
    else:
        methods = list(ALL_METHODS) if (args.include_lcmd or bmdal_present) else list(BUILTIN_METHODS)
        if not args.include_lcmd and not bmdal_present:
            print(
                "Note: benchmarks/third_party/bmdal_reg not found; running the 6 built-in methods "
                "(clone bmdal_reg and pass --include-lcmd to include LCMD).",
                flush=True,
            )

    if LCMD_METHOD in methods and not bmdal_present and not args.dry_run:
        raise SystemExit(
            "LCMD requested, but benchmarks/third_party/bmdal_reg is missing. "
            "Clone https://github.com/dholzmueller/bmdal_reg (commit af97eece7a513a2f3603e928c77e9e5d1c9ba7e9) first."
        )

    out_root = args.out_root if args.out_root.is_absolute() else REPO_ROOT / args.out_root
    env = _bench_env()

    for case in args.cases:
        for block in blocks:
            block_dir = out_root / case / f"block_{block:03d}"
            compare_cmd = [
                sys.executable,
                "compare.py",
                case,
                "--block", str(block),
                "--root-seed", str(args.root_seed),
                "--device", args.device,
                "--out", str(block_dir),
                "--methods", *methods,
            ]
            print(f"\n=== Comparison: {case} | block {block} ===", flush=True)
            print("$ " + shlex.join(compare_cmd), flush=True)
            if not args.dry_run:
                subprocess.run(compare_cmd, cwd=REPO_ROOT, env=env, check=True)

            if not args.skip_eval:
                eval_cmd = [
                    sys.executable,
                    "-m", "uncertainty_benchmark.posthoc_evaluation",
                    case,
                    "--block-dir", str(block_dir),
                    "--device", args.device,
                    "--all-metrics",
                ]
                print("$ " + shlex.join(eval_cmd), flush=True)
                if not args.dry_run:
                    subprocess.run(eval_cmd, cwd=REPO_ROOT, env=env, check=True)

    if not args.dry_run and not args.skip_eval:
        _aggregate_results(out_root, list(args.cases), blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
