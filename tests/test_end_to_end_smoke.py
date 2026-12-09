"""Fast end-to-end smoke suite verifying training, inference, active exploration,
all five benchmark experiments, paired comparison experiments, MF-AL, voxel mapping,
and 3D slope training/inference/reliability/slip-body workflows on CPU.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(REPO_ROOT / "slope" / "src"))

ALL_FIVE_CASES = (
    "two-sided-kink",
    "radial-kink",
    "tail-kink",
    "hysteretic-lab",
    "cantilever_beam_2d",
)
BUILTIN_COMPARISON_METHODS = (
    "RAND-Replay",
    "OURS-C",
    "NN-QBC-Var-M5",
    "QBC-LCB-k2",
    "MC-Dropout-Var-T30",
    "DIR-LDS-FDS",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _shrink_recipe(recipe):
    changes = dict(max_iter=2, refine_iter=2)
    if recipe.name == "network":
        changes["hidden_layer_sizes"] = (8, 8)
    elif recipe.name == "deep":
        changes.update(width=8, depth=2)
    else:
        changes.update(hidden=4, layers=1)
    return replace(recipe, **changes)


@pytest.mark.parametrize("case", ALL_FIVE_CASES)
def test_five_benchmarks_train_active_explore_refine_and_infer(case, monkeypatch, tmp_path):
    """End-to-end main.py (tail_holdout) workflow across all five benchmark problems:
    initial training -> active exploration (MCMC) -> cumulative refinement -> inference -> outputs.
    """
    import torch
    import protocol.checkpoint as ckpt
    from protocol.config import SamplerConfig, TailHoldoutConfig
    from protocol.surrogate import RECIPES
    from protocol.tail_runner import run_tail_case, write_tail_results
    from run_case import load_case

    torch.set_num_threads(1)
    monkeypatch.setattr(ckpt, "DEFAULT_ROOT", tmp_path / "ckpts")
    _, _, problem = load_case(case)
    monkeypatch.setitem(RECIPES, problem.recipe, _shrink_recipe(RECIPES[problem.recipe]))

    if case == "hysteretic-lab":
        cfg = TailHoldoutConfig(
            train_size=24,
            unconditional_holdout=6,
            audit_per_level=2,
            seeds_per_level=1,
            fit_size=6,
            validation_size=4,
        )
        sampler = SamplerConfig(population=30, conditional_probability=0.1, n_populations=5)
    else:
        cfg = TailHoldoutConfig(
            train_size=40,
            unconditional_holdout=10,
            audit_per_level=4,
            seeds_per_level=2,
            fit_size=10,
            validation_size=6,
        )
        sampler = SamplerConfig(population=60, conditional_probability=0.1, n_populations=5)

    result = run_tail_case(
        problem,
        root_seed=20260826,
        n_replicates=1,
        stages=2,
        checkpoints=True,
        sampler=sampler,
        cfg=cfg,
    )
    out_dir = tmp_path / case
    write_tail_results(result, out_dir, root_seed=20260826)

    for fname in ("level_table.csv", "aggregate.csv", "manifest.json"):
        path = out_dir / fname
        assert path.is_file() and path.stat().st_size > 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["problem"] == problem.name
    assert len(manifest["reference_thresholds"]) == 5

    # Verify stage-level outputs include base (A) and both active-exploration refined arms (C, C2)
    arms_present = {score.arm for score in result.scores}
    assert {"A", "C", "C2"}.issubset(arms_present)

    # Verify checkpoint resume succeeds cleanly
    resumed = run_tail_case(
        problem,
        root_seed=20260826,
        n_replicates=1,
        stages=2,
        checkpoints=True,
        sampler=sampler,
        cfg=cfg,
    )
    assert len(resumed.scores) == len(result.scores)


@pytest.mark.parametrize("case", ALL_FIVE_CASES)
def test_comparison_six_builtin_methods_and_posthoc_inference(case, monkeypatch, tmp_path):
    """End-to-end compare.py paired comparison + posthoc_evaluation --all-metrics
    across all five benchmarks and all six built-in learning methods.
    """
    import torch
    from protocol.surrogate import RECIPES
    import uncertainty_benchmark.contracts as contracts
    import uncertainty_benchmark.run_block as runner
    from uncertainty_benchmark.posthoc_evaluation import main as posthoc_main

    torch.set_num_threads(1)
    original = contracts._SPECS[case]
    is_osc = case == "hysteretic-lab"
    tiny = replace(
        original,
        train_size=20 if is_osc else 30,
        initial_holdout=5,
        replay_size=10,
        rounds=2,
        train_per_round=5,
        audit_per_round=5,
        subset_population=30 if is_osc else 40,
        refine_epochs=2,
    )
    monkeypatch.setitem(contracts._SPECS, case, tiny)
    monkeypatch.setitem(RECIPES, original.base_recipe, _shrink_recipe(RECIPES[original.base_recipe]))
    monkeypatch.setattr(runner, "QBC_POOL_SIZE", 80)
    monkeypatch.setattr(runner, "QBC_CHUNK_SIZE", 32)

    block_dir = tmp_path / case / "block_000"
    res = runner.run_seed_block(
        case,
        block=0,
        root_seed=2026090701,
        output=block_dir,
        methods=BUILTIN_COMPARISON_METHODS,
        device="cpu",
    )
    assert set(res["methods"]) == set(BUILTIN_COMPARISON_METHODS)
    expected_calls = tiny.initial_size + len(BUILTIN_COMPARISON_METHODS) * tiny.rounds * tiny.acquisition_per_round
    assert res["ledger"]["totals"]["physical_calls"] == expected_calls
    assert res["audit_labels_used_for_training"] == 0
    for method in BUILTIN_COMPARISON_METHODS:
        p = block_dir / runner._round_dir(method, 2) / "training_data.npz"
        with np.load(p) as z:
            assert len(z["tail_x"]) == 10
            assert len(z["replay_x"]) == 10

    # Idempotent resume (byte-identical ledger)
    before = (block_dir / "ledger.json").read_bytes()
    again = runner.run_seed_block(
        case,
        block=0,
        root_seed=2026090701,
        output=block_dir,
        methods=BUILTIN_COMPARISON_METHODS,
        device="cpu",
    )
    assert again["ledger"] == res["ledger"]
    assert (block_dir / "ledger.json").read_bytes() == before

    # Real inference on common 5,000-row tail set & weighted integration set via CLI
    rc = posthoc_main([case, "--block-dir", str(block_dir), "--device", "cpu", "--all-metrics"])
    assert rc == 0
    rows = json.loads((block_dir / "tail_evaluation.json").read_text(encoding="utf-8"))
    assert len(rows) == len(BUILTIN_COMPARISON_METHODS) * 2
    required_keys = {
        "method", "round", "e1", "e2", "e3", "e4", "e5", "E_tail",
        "shallow", "middle", "deepest", "q1", "q2", "q3", "q4", "q5", "delta_q",
        "spearman_b1", "spearman_b2", "spearman_b3", "spearman_b4", "spearman_b5", "spearman_mean",
    }
    for row in rows:
        assert required_keys.issubset(row)
        assert np.isfinite(row["E_tail"]) and np.isfinite(row["delta_q"])


@pytest.mark.parametrize("case", ("two-sided-kink", "tail-kink"))
def test_mf_al_end_to_end_and_native_inference(case, monkeypatch, tmp_path):
    """End-to-end MF-AL residual GP active learning, checkpoint restoration, and tail/quantile scoring."""
    import torch
    from external_adapters import mf_al
    from protocol.surrogate import RECIPES
    import uncertainty_benchmark.contracts as contracts
    import uncertainty_benchmark.run_block as runner
    from uncertainty_benchmark.posthoc_evaluation import evaluate_quantiles, evaluate_tail

    torch.set_num_threads(1)
    original = contracts._SPECS[case]
    tiny = replace(
        original,
        train_size=25,
        initial_holdout=5,
        replay_size=10,
        rounds=1,
        train_per_round=5,
        audit_per_round=5,
        subset_population=40,
        refine_epochs=1,
    )
    monkeypatch.setitem(contracts._SPECS, case, tiny)
    monkeypatch.setitem(RECIPES, original.base_recipe, _shrink_recipe(RECIPES[original.base_recipe]))

    shared_dir = tmp_path / case / "shared_block"
    runner.run_seed_block(
        case, block=0, root_seed=2026090701, output=shared_dir, methods=("OURS-C",), device="cpu"
    )
    mf_out = tmp_path / case / "mf_al_out"
    rc = mf_al.main([
        case, "--block", "0", "--shared-block", str(shared_dir),
        "--out", str(mf_out), "--additional-budget", "3",
    ])
    assert rc == 0
    model_candidates = sorted((mf_out / "models").glob("*/model.pkl"))
    assert model_candidates, "MF-AL did not commit any model checkpoint"
    restored = mf_al.restore_model(model_candidates[-1], case, device="cpu")
    tail_scores = evaluate_tail(restored, case)
    quant_scores = evaluate_quantiles(restored, case)
    assert np.isfinite(tail_scores["E_tail"]) and np.isfinite(quant_scores["delta_q"])


def test_slope_train_predict_ged_and_slip_body_end_to_end(monkeypatch, tmp_path):
    """End-to-end 3D slope surrogate training (joint + branch fine-tuning), predict_proxy CLI
    inference, released conditional GED failure-probability evaluation, and slip-body mask.
    """
    import torch
    from random_field_analysis.reliability.conditional_ged import load_conditional_ged
    from random_field_analysis.reliability.probability import evaluate_candidates
    from random_field_analysis.slip.stablegrow import body_mask_to_edge_label, stablegrow_body_mask
    from random_field_analysis.training.kfold import TrainConfig, run_kfold_training

    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    data_root = tmp_path / "datasets"
    in_dir = data_root / "Input"
    lbl_dir = data_root / "Label"
    in_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    # Create 4 tiny synthetic 16x16x16 volumes (2 blocks x 2 slopes) matching dataset naming
    fos_lines = []
    first_input = None
    for idx in range(4):
        slope_id = idx % 2
        inp = rng.uniform(1.0, 9.0, size=(2, 16, 16, 16)).astype(np.float32)
        inp[:, :2, :, :] = -1.0  # air voxels
        lbl = rng.uniform(0.0, 0.8, size=(3, 16, 16, 16)).astype(np.float32)
        lbl[:, :2, :, :] = 0.0
        in_path = in_dir / f"{idx}-{slope_id},10.0,0.0,10.0,0.0.npy"
        lbl_path = lbl_dir / f"{idx}-{slope_id},1.0,0.0,1.0,0.0,1.0,0.0.npy"
        np.save(in_path, inp)
        np.save(lbl_path, lbl)
        if first_input is None:
            first_input = in_path
        fos_lines.append(f"{1.2 + 0.2 * idx:.4f}")
    fos_file = data_root / "Fs.txt"
    fos_file.write_text("\n".join(fos_lines) + "\n", encoding="utf-8")

    # 1. Dual-branch 3D convolutional surrogate training (joint OHEM+MSE + frozen-encoder branch fine-tuning + validation)
    out_root = tmp_path / "kfold_out"
    cfg = TrainConfig(
        data_root=data_root,
        fos_file=fos_file,
        output_root=out_root,
        kfold=2,
        num_slopes=2,
        epochs=1,
        branch_finetune_epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        fs_scale_min=0.5,
        fs_scale_max=3.5,
        validation_holdout=0,
        device="cpu",
        seed=42,
    )
    run_kfold_training(cfg)

    ckpt_path = out_root / "fold_1" / "fold_1UCN_state_dict.pt"
    pairs_path = out_root / "fold_1" / "fs_eval_pairs.csv"
    assert ckpt_path.is_file() and pairs_path.is_file()
    pairs_df = pd.read_csv(pairs_path)
    assert len(pairs_df) == 2 and {"row_index", "slope", "y_hat", "y_true", "error"}.issubset(pairs_df.columns)

    # 2. Real CLI inference via slope/scripts/predict_proxy.py on the newly trained checkpoint
    predict_mod = _load_module("predict_proxy_smoke", REPO_ROOT / "slope/scripts/predict_proxy.py")
    pred_dir = tmp_path / "preds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_proxy.py",
            "--checkpoint", str(ckpt_path),
            "--input", str(first_input),
            "--output", str(pred_dir),
            "--device", "cpu",
        ],
    )
    predict_mod.main()
    pred_npz = pred_dir / f"{first_input.stem}_prediction.npz"
    assert pred_npz.is_file()
    with np.load(pred_npz) as z:
        assert z["fos"].shape == (1,) and np.all(np.isfinite(z["fos"]))
        assert z["displacement"].shape == (1, 3, 16, 16, 16) and np.all(np.isfinite(z["displacement"]))

    # 3. Released conditional GED models (all 10 slopes) + conditional failure probability
    ged_root = REPO_ROOT / "slope/weights/conditional_ged"
    for slope_id in range(10):
        model = load_conditional_ged(ged_root / "fold_1/Verify" / f"slope_{slope_id}/ged_params.txt")
        beta, loc, scale = model.conditional_params(np.array([0.9, 1.1, 1.5]))
        assert np.all(np.isfinite(beta)) and np.all(np.isfinite(loc)) and np.all(scale > 0)

    candidates = pd.DataFrame({
        "slope": [0, 0, 1, 1],
        "level": [1, 2, 1, 2],
        "y_hat": [1.05, 0.92, 1.25, 1.02],
    })
    records, levels, slopes = evaluate_candidates(
        candidates, {"keep_ratio": 0.1, "first_level": 1, "max_probability_levels": 2}, ged_root
    )
    assert len(records) == 4 and len(levels) == 4 and len(slopes) == 2
    assert np.all((slopes["failure_probability"] >= 0.0) & (slopes["failure_probability"] <= 1.0))

    # 4. 3D sliding-body reconstruction
    domain = np.ones((12, 12, 12), dtype=bool)
    disp = np.full((12, 12, 12), 0.01, dtype=np.float64)
    disp[6:, 6:, 3:9] = 1.5
    classify, labels, body, valid, centers = stablegrow_body_mask(
        disp, domain, air_threshold=0.0, vertical_axis=1, min_stable_region=50
    )
    edge = body_mask_to_edge_label(body, valid)
    assert body.shape == disp.shape and edge.shape == disp.shape and int(body.sum()) > 0


def test_released_datasets_tables_and_video_manifest_integrity():
    for case in ALL_FIVE_CASES:
        with np.load(REPO_ROOT / "data/common_data" / case / "tail/samples.npz") as z:
            assert z["x_latent"].shape[0] == 5000
            for band in range(1, 6):
                assert int(np.sum(z["partition"] == band)) == 1000
        with np.load(REPO_ROOT / "data/common_data" / case / "integration/samples.npz") as z:
            assert z["x_latent"].shape[0] == z["weight"].shape[0] > 0
        th = json.loads((REPO_ROOT / "data/references" / case / "thresholds.json").read_text())
        sc = json.loads((REPO_ROOT / "data/references" / case / "nominal_scale.json").read_text())
        assert len(th["severity_thresholds"]) == 6
        assert sc["iqr"] > 0

    fte = pd.read_csv(REPO_ROOT / "data/benchmark_results/final_tail_errors.csv")
    assert len(fte) == 1630
    assert set(fte["case_id"].unique()) == set(ALL_FIVE_CASES)
    for csv_name in (
        "table1_endpoint_summary.csv",
        "si_table4_segment_errors.csv",
        "si_table5_tail_multiples.csv",
        "si_table6_band_spearman.csv",
        "comparison_cpu_runtime_summary.csv",
    ):
        df = pd.read_csv(REPO_ROOT / "data/benchmark_results" / csv_name)
        assert not df.empty

    vm_csv = pd.read_csv(REPO_ROOT / "data/voxel_interpolation_analysis/summary_crossing_voxel_nrmse.csv")
    assert len(vm_csv) == 12

    video_manifest = json.loads((REPO_ROOT / "data/supplementary_videos/manifest.json").read_text())
    assert len(video_manifest.get("cases", video_manifest)) >= 5
    for case in ALL_FIVE_CASES:
        assert (REPO_ROOT / "data/supplementary_videos" / f"{case}.npz").is_file()


def test_voxel_mapping_all_four_methods_on_synthetic_3x3x3_mesh():
    vm = _load_module(
        "evaluate_voxel_mapping_smoke",
        REPO_ROOT / "data/voxel_interpolation_analysis/evaluate_voxel_mapping.py",
    )
    coords_1d = np.array([0.0, 2.0, 4.0, 6.0])
    nx = ny = nz = len(coords_1d)
    nodes = np.array(
        [[x, y, z] for x in coords_1d for y in coords_1d for z in coords_1d],
        dtype=np.float64,
    )

    def nid(ix, iy, iz):
        return ix * ny * nz + iy * nz + iz

    elems = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                elems.append([
                    nid(ix, iy, iz), nid(ix + 1, iy, iz), nid(ix + 1, iy + 1, iz), nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1), nid(ix + 1, iy, iz + 1), nid(ix + 1, iy + 1, iz + 1), nid(ix, iy + 1, iz + 1),
                ])
    elems = np.asarray(elems, dtype=np.int64)
    centers = nodes[elems].mean(axis=1)
    vals = np.column_stack([
        20.0 + 1.5 * centers[:, 0] + 0.8 * centers[:, 1] + 0.4 * centers[:, 2],
        10_000.0 + 1_200.0 * centers[:, 0] + 600.0 * centers[:, 1] + 300.0 * centers[:, 2],
    ])
    grid = np.array([[i, j, k] for i in range(1, 6) for j in range(1, 6) for k in range(1, 6)], dtype=np.int64)

    summary = vm.evaluate_single_case(
        nodes=nodes,
        elems=elems,
        centers=centers,
        grid=grid,
        vals=vals,
        methods=("nearest", "linear", "tps", "cubic"),
        shape=(7, 7, 7),
        n_sub=4,
        rbf_neighbors=16,
    )
    assert 0.0 < summary["classification"]["enclosed_share"] < 1.0
    assert summary["mean_crossing_inside_fraction"] == pytest.approx(1.0)
    n_err = summary["methods"]["nearest"]["metrics"]["all_crossing"]["mean"]
    for m in ("linear", "tps", "cubic"):
        err = summary["methods"][m]["metrics"]["all_crossing"]["mean"]
        assert np.isfinite(err) and err < n_err
