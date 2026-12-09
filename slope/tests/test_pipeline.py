from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gennorm

from random_field_analysis.reliability.conditional_ged import fit_conditional_ged_runtime, load_conditional_ged
from random_field_analysis.reliability.probability import evaluate_candidates, model_path

ROOT = Path(__file__).resolve().parents[1]

def test_refitted_spline_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    predictions = np.linspace(0.7, 2.0, 150)
    errors = 0.01 * predictions + rng.normal(0, 0.025, len(predictions))
    model = fit_conditional_ged_runtime(errors, predictions)
    spec = importlib.util.spec_from_file_location("fit_script", ROOT / "scripts/fit_conditional_ged.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "ged_params.txt"
    module._write_runtime(model, path)
    restored = load_conditional_ged(path)
    assert model.param_form == "spline"
    assert len(model.edges) - 1 == 4
    assert restored.sigma_inflation == 1.12
    assert "PitX" not in path.read_text()
    for expected, actual in zip(model.conditional_params(predictions), restored.conditional_params(predictions)):
        np.testing.assert_array_equal(actual, expected)

def test_failure_probability_keeps_slopes_and_levels_separate(tmp_path):
    for slope in (0, 1):
        target = tmp_path / "fold_1" / "Verify" / f"slope_{slope}" / "ged_params.txt"
        target.parent.mkdir(parents=True)
        target.write_text("Mode: single\nBeta: 2\nLoc: 0\nScale: 0.1\nSigmaInflation: 1.12\n")
    frame = pd.DataFrame({
        "slope": [0, 0, 0, 0, 1, 1, 1, 1],
        "level": [1, 1, 2, 2, 1, 1, 2, 2],
        "y_hat": [.85, .9, .7, .8, 1.2, 1.3, .95, 1.1],
    })
    cfg = {"keep_ratio": .1, "first_level": 1, "max_probability_levels": 2}
    records, levels, slopes = evaluate_candidates(frame, cfg, tmp_path)
    first = slopes.loc[slopes.slope == 0].iloc[0]
    second = slopes.loc[slopes.slope == 1].iloc[0]
    assert first.selected_level == 1
    assert second.selected_level == 2
    expected_first = .1 * np.mean(1 - gennorm.cdf(np.array([.85, .9]) - 1, 2, scale=.112))
    expected_second = .01 * np.mean(1 - gennorm.cdf(np.array([.95, 1.1]) - 1, 2, scale=.112))
    assert first.failure_probability == pytest.approx(expected_first)
    assert second.failure_probability == pytest.approx(expected_second)
    assert len(records) == 8 and len(levels) == 4

def test_missing_fold_cannot_reuse_another_fold(tmp_path):
    target = tmp_path / "fold_1" / "Verify" / "slope_0" / "ged_params.txt"
    target.parent.mkdir(parents=True)
    target.write_text("Mode: single\nBeta: 2\nLoc: 0\nScale: 0.1\n")
    with pytest.raises(FileNotFoundError):
        model_path(tmp_path, "fold_2", 0)

@pytest.mark.parametrize("relative", [
    "weights/surrogate/5BUCN.pt",
    "weights/kfold/base/fold_1/fold_1UCN.pt",
    "weights/kfold/refinement/fold_1/fold_1UCN.pt",
])
def test_released_legacy_checkpoints_forward(relative):
    torch = pytest.importorskip("torch")
    from random_field_analysis.models.checkpoints import load_checkpoint, restore_fos
    torch.set_num_threads(1)
    model = load_checkpoint(ROOT / relative, trust_legacy_pickle=True).eval()
    with torch.inference_mode():
        fos, displacement = model(torch.zeros(1, 2, 16, 16, 16))
    assert fos.shape == (1,)
    assert displacement.shape == (1, 3, 16, 16, 16)
    assert torch.isfinite(fos).all()
    with pytest.raises(ValueError):
        restore_fos(fos, model)

def test_checkpoint_retains_fos_units(tmp_path):
    torch = pytest.importorskip("torch")
    from random_field_analysis.models.checkpoints import build_model, load_checkpoint, restore_fos, save_state_dict_checkpoint
    torch.set_num_threads(1)
    model = build_model()
    path = tmp_path / "model.pt"
    save_state_dict_checkpoint(model, path, fos_range=(.5, 3.5))
    loaded = load_checkpoint(path)
    values = torch.tensor([0., .5, 1.])
    torch.testing.assert_close(restore_fos(values, loaded), torch.tensor([.5, 2., 3.5]))
    with pytest.raises(ValueError):
        restore_fos(values, loaded, (0., 1.))


@pytest.mark.parametrize("variant", ["M0", "M1", "M2", "M3"])
def test_ablation_variants_forward_loss_and_checkpoint_roundtrip(variant, tmp_path):
    torch = pytest.importorskip("torch")
    from torch import nn
    from random_field_analysis.models.ablations import (
        AllValidDisplacementLoss,
        GlobalAveragePool3D,
        build_displacement_loss,
        build_variant_model,
        get_variant_config,
    )
    from random_field_analysis.models.checkpoints import load_checkpoint, save_state_dict_checkpoint
    from random_field_analysis.models.resunet import OHEM, SpatialAttention3D, SpatialAttentionPool3D

    torch.set_num_threads(1)
    torch.manual_seed(0)
    cfg = get_variant_config(variant)
    model = build_variant_model(variant, in_channels=2, out_channels=3).eval()
    loss_fn = build_displacement_loss(variant)

    if variant == "M1":
        for stage in (model.dis_stage1, model.dis_stage2, model.dis_stage3, model.dis_stage4):
            assert not any(isinstance(m, SpatialAttention3D) for m in stage.modules())
            assert isinstance(stage[3], nn.Identity)
    if variant == "M2":
        assert isinstance(model.fs_pool, GlobalAveragePool3D)
    else:
        assert isinstance(model.fs_pool, SpatialAttentionPool3D)
    if variant == "M3":
        assert isinstance(loss_fn, AllValidDisplacementLoss)
        assert cfg.dis_topk == 1.0
    else:
        assert isinstance(loss_fn, OHEM)
        assert cfg.dis_topk == 0.5

    x = torch.randn(1, 2, 16, 16, 16)
    y = torch.randn(1, 3, 16, 16, 16)
    mask = torch.zeros(1, 3, 16, 16, 16, dtype=torch.bool)
    mask[:, :, :2, :, :] = True
    with torch.inference_mode():
        fs, disp = model(x)
        loss = loss_fn(disp, y, mask, topk=cfg.dis_topk)
    assert fs.shape == (1,) and disp.shape == (1, 3, 16, 16, 16)
    assert torch.isfinite(fs).all() and torch.isfinite(disp).all() and torch.isfinite(loss)

    ckpt_path = tmp_path / f"{variant}.pt"
    save_state_dict_checkpoint(model, ckpt_path, fos_range=(0.5, 3.5))
    restored = load_checkpoint(ckpt_path, trust_legacy_pickle=False).eval()
    with torch.inference_mode():
        fs2, disp2 = restored(x)
    assert torch.equal(fs, fs2) and torch.equal(disp, disp2)


@pytest.mark.parametrize(
    "variant,epochs,branch_epochs",
    [("M0", 1, 0), ("M1", 1, 1), ("M2", 1, 1), ("M3", 1, 1)],
)
def test_kfold_training_runs_ablation_variants(variant, epochs, branch_epochs, tmp_path):
    torch = pytest.importorskip("torch")
    import json
    from random_field_analysis.training.kfold import TrainConfig, run_kfold_training

    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    data_root = tmp_path / "datasets"
    in_dir = data_root / "Input"
    lbl_dir = data_root / "Label"
    in_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    fos_lines = []
    for idx in range(4):
        slope_id = idx % 2
        inp = rng.uniform(1.0, 9.0, size=(2, 16, 16, 16)).astype(np.float32)
        inp[:, :2, :, :] = -1.0
        lbl = rng.uniform(0.0, 0.8, size=(3, 16, 16, 16)).astype(np.float32)
        lbl[:, :2, :, :] = 0.0
        np.save(in_dir / f"{idx}-{slope_id},10.0,0.0,10.0,0.0.npy", inp)
        np.save(lbl_dir / f"{idx}-{slope_id},1.0,0.0,1.0,0.0,1.0,0.0.npy", lbl)
        fos_lines.append(f"{1.2 + 0.2 * idx:.4f}")
    fos_file = data_root / "Fs.txt"
    fos_file.write_text("\n".join(fos_lines) + "\n", encoding="utf-8")

    out_root = tmp_path / f"out_{variant}"
    run_kfold_training(
        TrainConfig(
            data_root=data_root,
            fos_file=fos_file,
            output_root=out_root,
            kfold=2,
            num_slopes=2,
            epochs=epochs,
            branch_finetune_epochs=branch_epochs,
            batch_size=2,
            learning_rate=1e-3,
            validation_holdout=0,
            device="cpu",
            seed=42,
            variant=variant,
            folds=(1,),
        )
    )
    meta = json.loads((out_root / "fold_1" / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["variant"] == variant
    assert meta["model_seed"] == 42001
    assert meta["sampler_seed"] == 42
    assert (out_root / "fold_1" / "fold_1UCN_state_dict.pt").is_file()
    assert not (out_root / "fold_2").exists()


def test_ablation_variants_share_identical_initial_weights_on_shared_layers():
    torch = pytest.importorskip("torch")
    from random_field_analysis.models.ablations import build_variant_model

    torch.set_num_threads(1)
    torch.manual_seed(42001)
    m0 = build_variant_model("M0", in_channels=2, out_channels=3)
    m0_state = m0.state_dict()
    for variant in ("M1", "M2", "M3"):
        torch.manual_seed(42001)
        mv_state = build_variant_model(variant, in_channels=2, out_channels=3).state_dict()
        shared_keys = set(m0_state).intersection(mv_state)
        assert shared_keys
        for key in shared_keys:
            assert torch.equal(m0_state[key], mv_state[key]), f"{variant} diverged at {key}"
