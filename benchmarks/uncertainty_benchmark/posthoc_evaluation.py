from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from .common_student import restore_student
from .contracts import available_cases, load_case_contract
from .strategies import IMPLEMENTED_METHODS

DATA = Path(__file__).resolve().parents[2] / "data"


def _check_non_overlap(x: np.ndarray, training_x: np.ndarray | None, label: str) -> None:
    if training_x is None:
        return
    train = {row.tobytes() for row in np.ascontiguousarray(training_x, dtype=np.float64)}
    if any(row.tobytes() in train for row in np.ascontiguousarray(x, dtype=np.float64)):
        raise ValueError(f"{label} evaluation inputs overlap the training inputs")


def _load_iqr_scale(case: str) -> float:
    scale = float(json.loads((DATA / "references" / case / "nominal_scale.json").read_text())["iqr"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid response IQR")
    return scale


def _weighted_left_inverse_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    exceedance_probs: Sequence[float],
) -> np.ndarray:
    """Left inverse of the common nominal-weight CDF for adverse-severity values."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if vals.shape != w.shape or not np.isfinite(vals).all() or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("invalid values or weights for weighted quantile evaluation")
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("integration weights must have a positive finite sum")
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    cdf = np.cumsum(w[order], dtype=np.float64) / total
    targets = np.clip(1.0 - np.asarray(exceedance_probs, dtype=np.float64), 0.0, 1.0)
    idx = np.clip(np.searchsorted(cdf, targets, side="left"), 0, len(sorted_vals) - 1)
    return sorted_vals[idx]


def evaluate_tail(student, case, training_x=None):
    with np.load(DATA / "common_data" / case / "tail/samples.npz") as z:
        x, y, bands = z["x_latent"], z["y_hf"], z["partition"]
    _check_non_overlap(x, training_x, "tail")
    scale = _load_iqr_scale(case)
    prediction = np.asarray(student.predict(x)).reshape(-1)
    if prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid predictions")
    errors = []
    for band in range(1, 6):
        selected = bands == band
        if selected.sum() != 1000:
            raise ValueError("each tail band requires 1000 evaluation inputs")
        errors.append(float(np.mean(np.abs(prediction[selected] - y[selected])) / scale))
    return dict(e1=errors[0], e2=errors[1], e3=errors[2], e4=errors[3], e5=errors[4],
                E_tail=float(np.mean(errors)), shallow=float(np.mean(errors[:2])),
                middle=float(np.mean(errors[2:4])), deepest=errors[4])


def evaluate_quantiles(student, case, training_x=None):
    """Normalized quantile-threshold error delta_q across five exceedance levels (SI Eq. S5)."""
    resolved = load_case_contract(case)
    with np.load(DATA / "common_data" / case / "integration/samples.npz") as z:
        x, weights = z["x_latent"], z["weight"]
    _check_non_overlap(x, training_x, "integration")
    scale = _load_iqr_scale(case)
    thresholds = json.loads((DATA / "references" / case / "thresholds.json").read_text())
    alphas = list(thresholds["alpha_target"])[:5]
    ref_severity = np.asarray(thresholds["severity_thresholds"][:5], dtype=np.float64)
    prediction = np.asarray(student.predict(x), dtype=np.float64).reshape(-1)
    if prediction.shape != weights.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid predictions on integration set")
    severity = prediction if resolved.contract.adverse == "upper" else -prediction
    proxy_severity = _weighted_left_inverse_quantiles(severity, weights, alphas)
    gaps = np.abs(proxy_severity - ref_severity) / scale
    return dict(
        q1=float(gaps[0]),
        q2=float(gaps[1]),
        q3=float(gaps[2]),
        q4=float(gaps[3]),
        q5=float(gaps[4]),
        delta_q=float(np.mean(gaps)),
    )


def evaluate_band_spearman(student, case, training_x=None):
    """Within-band Spearman rank correlation across the five tail probability bands (SI Table 6).

    Returns ``None`` for any band where predictions or true responses are constant
    (where rank correlation is mathematically undefined) so JSON serialization never
    emits non-standard ``NaN`` values.
    """
    with np.load(DATA / "common_data" / case / "tail/samples.npz") as z:
        x, y, bands = z["x_latent"], z["y_hf"], z["partition"]
    _check_non_overlap(x, training_x, "tail")
    prediction = np.asarray(student.predict(x), dtype=np.float64).reshape(-1)
    if prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid predictions")
    rhos: list[float | None] = []
    for band in range(1, 6):
        selected = bands == band
        if selected.sum() != 1000:
            raise ValueError("each tail band requires 1000 evaluation inputs")
        pred_b = prediction[selected]
        y_b = y[selected]
        if np.all(pred_b == pred_b[0]) or np.all(y_b == y_b[0]):
            rhos.append(None)
            continue
        rho = float(spearmanr(pred_b, y_b).statistic)
        rhos.append(rho if np.isfinite(rho) else None)
    finite_rhos = [r for r in rhos if r is not None]
    return dict(
        spearman_b1=rhos[0],
        spearman_b2=rhos[1],
        spearman_b3=rhos[2],
        spearman_b4=rhos[3],
        spearman_b5=rhos[4],
        spearman_mean=float(np.mean(finite_rhos)) if len(finite_rhos) == 5 else None,
    )


def paired_sign_test_holm(
    paired_differences: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, float | int]]:
    """Exact two-sided paired sign test with Holm step-down correction (SI Eq. S6).

    Positive entries correspond to paired runs where the control error exceeds
    the proposed method's error; zero differences are excluded before testing.
    """
    raw_results: dict[str, dict[str, float | int]] = {}
    for name, diffs in paired_differences.items():
        arr = np.asarray(diffs, dtype=np.float64).reshape(-1)
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite paired differences for {name}")
        nonzero = arr[arr != 0.0]
        n = int(nonzero.size)
        s = int(np.sum(nonzero > 0.0))
        if n == 0:
            p_unadj = 1.0
        else:
            k = min(s, n - s)
            tail_prob = sum(math.comb(n, j) for j in range(k + 1)) * (0.5 ** n)
            p_unadj = float(min(1.0, 2.0 * tail_prob))
        raw_results[name] = {"n_nonzero": n, "n_positive": s, "p_unadjusted": p_unadj}

    ordered = sorted(raw_results.items(), key=lambda item: item[1]["p_unadjusted"])
    m = len(ordered)
    running_max = 0.0
    for idx, (name, entry) in enumerate(ordered):
        candidate = min(1.0, (m - idx) * float(entry["p_unadjusted"]))
        running_max = max(running_max, candidate)
        raw_results[name]["p_holm"] = float(running_max)
    return raw_results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=available_cases())
    parser.add_argument("--block-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--all-metrics",
        action="store_true",
        help="Also compute weighted quantile threshold error (delta_q) and band-wise Spearman rank correlations.",
    )
    args = parser.parse_args(argv)
    resolved = load_case_contract(args.case)
    request = json.loads((args.block_dir / "request.json").read_text())["request"]
    if request["case"] != args.case:
        raise ValueError("block belongs to another case")
    with np.load(args.block_dir / "shared/base_training.npz") as z:
        initial_x = z["x"]
    rows = []
    for method in IMPLEMENTED_METHODS:
        folder = args.block_dir / "methods" / method.lower().replace("-", "_")
        for round_index in range(1, resolved.contract.rounds + 1):
            current = folder / f"round_{round_index:02d}"
            if not (current / "complete.json").is_file():
                continue
            with (current / "student.pkl").open("rb") as f:
                student = restore_student(pickle.load(f), resolved.problem, device=args.device)
            with np.load(current / "training_data.npz") as z:
                train_x = np.vstack([initial_x, z["tail_x"]])
            row = dict(method=method, round=round_index, **evaluate_tail(student, args.case, train_x))
            if args.all_metrics:
                row.update(evaluate_quantiles(student, args.case, train_x))
                row.update(evaluate_band_spearman(student, args.case, train_x))
            rows.append(row)
    output = args.block_dir / "tail_evaluation.json"
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
