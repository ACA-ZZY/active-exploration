"""Unit tests for post-hoc evaluation metrics, cross-round deduplication, BSS portability, and voxel mapping."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from protocol.config import TailHoldoutConfig
from protocol.problem import Problem
from protocol.sampler import Level, SubsetRun
from protocol.tail_holdout import _exact_row_key, harvest
from uncertainty_benchmark.contracts import load_case_contract
from uncertainty_benchmark.posthoc_evaluation import (
    DATA,
    evaluate_band_spearman,
    evaluate_quantiles,
    paired_sign_test_holm,
)


def _load_voxel_module():
    path = REPO_ROOT / "data/voxel_interpolation_analysis/evaluate_voxel_mapping.py"
    spec = importlib.util.spec_from_file_location("evaluate_voxel_mapping", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_quantiles_and_band_spearman_on_true_and_shifted_response():
    resolved = load_case_contract("two-sided-kink")
    scale = json.loads((DATA / "references/two-sided-kink/nominal_scale.json").read_text())["iqr"]

    class TrueResponse:
        def predict(self, x):
            return resolved.problem.evaluate(x)

    class ShiftedResponse:
        def predict(self, x):
            return resolved.problem.evaluate(x) - scale  # +scale in lower-tail adverse severity

    q_true = evaluate_quantiles(TrueResponse(), "two-sided-kink")
    assert set(q_true) == {"q1", "q2", "q3", "q4", "q5", "delta_q"}
    assert q_true["delta_q"] < 2e-3

    q_shift = evaluate_quantiles(ShiftedResponse(), "two-sided-kink")
    assert abs(q_shift["delta_q"] - 1.0) < 2e-3

    sp_true = evaluate_band_spearman(TrueResponse(), "two-sided-kink")
    assert set(sp_true) == {
        "spearman_b1", "spearman_b2", "spearman_b3", "spearman_b4", "spearman_b5", "spearman_mean"
    }
    assert abs(sp_true["spearman_mean"] - 1.0) < 1e-12


def test_evaluate_band_spearman_handles_constant_predictions_without_nan():
    class ConstantResponse:
        def predict(self, x):
            return np.zeros(len(x), dtype=np.float64)

    sp_const = evaluate_band_spearman(ConstantResponse(), "two-sided-kink")
    assert all(value is None for value in sp_const.values())
    # Must serialize as strict RFC 8259 JSON without NaN
    dumped = json.dumps(sp_const, allow_nan=False)
    assert "NaN" not in dumped
    assert json.loads(dumped) == sp_const


def test_paired_sign_test_holm_matches_si_eq_s6():
    # Ten positive differences across all five benchmark cases (SI Section 2 / Eq. S6)
    diffs = {f"case_{i}": [1.0] * 10 for i in range(5)}
    res = paired_sign_test_holm(diffs)
    expected_unadj = 2.0 * (0.5 ** 10)  # 0.001953125
    expected_holm = 5.0 * expected_unadj  # 0.009765625
    for entry in res.values():
        assert entry["n_nonzero"] == 10
        assert entry["n_positive"] == 10
        assert abs(entry["p_unadjusted"] - expected_unadj) < 1e-15
        assert abs(entry["p_holm"] - expected_holm) < 1e-15


def test_tail_holdout_harvest_excludes_prior_round_inputs():
    rng = np.random.default_rng(42)
    samples = np.arange(40, dtype=np.float64).reshape(20, 2)
    values = -samples[:, 0]
    run = SubsetRun(
        levels=[
            Level(
                index=1,
                nominal_probability=0.1,
                samples=samples,
                values=values,
                threshold=-10.0,
                seed_indices=np.array([18, 19]),
                acceptance_rate=None,
                scaling_trace=(),
                new_evaluations=20,
            )
        ],
        total_evaluations=20,
    )
    problem = Problem(
        name="tiny", dimension=2, adverse="lower", recipe="network", response=lambda x: -x[:, 0]
    )
    cfg = TailHoldoutConfig(audit_per_level=5, seeds_per_level=3)

    prior_excluded = {_exact_row_key(samples[19]), _exact_row_key(samples[18])}
    got = harvest(run, problem, np.array([-10.0]), rng, cfg=cfg, excluded=prior_excluded)
    selected_keys = {_exact_row_key(r) for r in np.vstack([got.train_x, got.holdout_x])}
    assert selected_keys.isdisjoint(prior_excluded)
    assert len(selected_keys) == 5


def test_tail_holdout_build_arms_rejects_conflicting_checkpoint_cache(monkeypatch):
    import protocol.tail_holdout as th
    from protocol.config import SamplerConfig

    class DummySurrogate:
        def __init__(self, *args, **kwargs):
            self._feature_map = None
            self._sequence_map = None
            self.lineage = 0

        def fit(self, x, y):
            self.lineage = len(x)
            return self

        def clone_frozen(self, seed=None):
            clone = DummySurrogate()
            clone.lineage = self.lineage
            return clone

        def continue_fit(self, x, y, new_labels=0, groups=None):
            self.lineage += int(new_labels)
            return self

        def predict(self, x):
            return -np.asarray(x, dtype=float)[:, 0]

    # Build synthetic stage-1 (valid) and stage-2 (conflicting: repeats stage-1 train_x[0]) caches
    stage1_tx = np.array([[10.0, 0.0], [11.0, 0.0], [12.0, 0.0], [13.0, 0.0], [14.0, 0.0]])
    stage1_hx = np.array([[20.0, 0.0], [21.0, 0.0], [22.0, 0.0], [23.0, 0.0], [24.0, 0.0]])
    stage1_harvest = th.TailHarvest(
        train_x=stage1_tx, train_y=-stage1_tx[:, 0], train_proxy=-stage1_tx[:, 0],
        holdout_x=stage1_hx, holdout_y=-stage1_hx[:, 0], holdout_proxy=-stage1_hx[:, 0],
        true_calls=10, per_level_precision=[1.0] * 5,
    )
    # Conflict: first row duplicates stage1_tx[0]
    bad_stage2_tx = np.array([[10.0, 0.0], [31.0, 0.0], [32.0, 0.0], [33.0, 0.0], [34.0, 0.0]])
    bad_stage2_hx = np.array([[40.0, 0.0], [41.0, 0.0], [42.0, 0.0], [43.0, 0.0], [44.0, 0.0]])
    bad_stage2_harvest = th.TailHarvest(
        train_x=bad_stage2_tx, train_y=-bad_stage2_tx[:, 0], train_proxy=-bad_stage2_tx[:, 0],
        holdout_x=bad_stage2_hx, holdout_y=-bad_stage2_hx[:, 0], holdout_proxy=-bad_stage2_hx[:, 0],
        true_calls=10, per_level_precision=[1.0] * 5,
    )

    class MemoryStore:
        def __init__(self, initial_cache):
            self.cache = dict(initial_cache)
            self.saved_loops = []

        def load(self, loop):
            return self.cache.get(loop)

        def save(self, loop, payload):
            self.cache[loop] = payload
            self.saved_loops.append(loop)

    store = MemoryStore({
        0: {"model": DummySurrogate()},
        1: {"model": DummySurrogate(), "harvest": stage1_harvest, "navigator": DummySurrogate()},
        2: {"model": DummySurrogate(), "harvest": bad_stage2_harvest, "navigator": DummySurrogate()},
    })
    recomputed_stages = []

    def fake_retry(model, *, seed, problem, reference_cutoffs, sampler, cfg, excluded=None, **kwargs):
        recomputed_stages.append(len(excluded or ()))
        fresh_tx = np.array([[100.0, 0.0], [101.0, 0.0], [102.0, 0.0], [103.0, 0.0], [104.0, 0.0]])
        fresh_hx = np.array([[200.0, 0.0], [201.0, 0.0], [202.0, 0.0], [203.0, 0.0], [204.0, 0.0]])
        for row in np.vstack([fresh_tx, fresh_hx]):
            assert _exact_row_key(row) not in (excluded or set())
        return th.TailHarvest(
            train_x=fresh_tx, train_y=-fresh_tx[:, 0], train_proxy=-fresh_tx[:, 0],
            holdout_x=fresh_hx, holdout_y=-fresh_hx[:, 0], holdout_proxy=-fresh_hx[:, 0],
            true_calls=10, per_level_precision=[1.0] * 5,
        )

    monkeypatch.setattr(th, "Surrogate", DummySurrogate)
    monkeypatch.setattr(th.LoopStore, "open", classmethod(lambda cls, **kw: store))
    monkeypatch.setattr(th, "_harvest_with_unique_retry", fake_retry)

    cfg = TailHoldoutConfig(
        train_size=10, unconditional_holdout=4, audit_per_level=2, seeds_per_level=1,
        fit_size=4, validation_size=2,
    )
    problem = Problem(
        name="tiny", dimension=2, adverse="lower", recipe="network", response=lambda x: -x[:, 0]
    )
    dummy_ref = SubsetRun(
        levels=[
            Level(
                index=i, nominal_probability=0.1 ** i,
                samples=np.zeros((2, 2)), values=np.zeros(2), threshold=-float(i),
                seed_indices=np.array([0]), acceptance_rate=None, scaling_trace=(), new_evaluations=2,
            )
            for i in range(1, 6)
        ],
        total_evaluations=10,
    )
    out = th.build_arms(
        problem, dummy_ref, np.random.default_rng(7),
        seeds={"model": 1, "acquire": 2, "reuse": 3, "holdout": 4},
        cfg=cfg, stages=2, checkpoints=True, sampler=SamplerConfig(),
    )
    # Stage 1 cache was valid and reused; Stage 2 conflicting cache was rejected and recomputed
    assert len(recomputed_stages) == 1
    assert store.saved_loops == [2]
    keys1 = {_exact_row_key(r) for r in np.vstack([out["harvest"].train_x, out["harvest"].holdout_x])}
    keys2 = {_exact_row_key(r) for r in np.vstack([out["harvest2"].train_x, out["harvest2"].holdout_x])}
    assert keys1.isdisjoint(keys2)


def test_bss_runner_pin_and_mexext_validation(monkeypatch, tmp_path):
    from external_adapters.bss_cases import runner

    # Platform without sched_getaffinity should return skipped record instead of crashing
    monkeypatch.setattr(runner.os, "name", "posix")
    if hasattr(runner.os, "sched_getaffinity"):
        monkeypatch.delattr(runner.os, "sched_getaffinity")
    rec = runner._pin_pid(runner.os.getpid(), 0)
    assert rec["mechanism"] == "unsupported-platform-skipped"

    # On macOS Apple Silicon, a Windows .mexw64 binary alone must be rejected
    monkeypatch.setattr(runner.sys, "platform", "darwin")
    monkeypatch.setattr(runner.platform, "machine", lambda: "arm64")
    fake_bss = tmp_path / "bss"
    bss_dir = fake_bss / "functions" / "bss"
    bss_dir.mkdir(parents=True)
    (bss_dir / "replicate_particles.mexw64").write_bytes(b"win-mex")
    (fake_bss / "stk-2.4.0-allpurpose.tar.gz").write_bytes(b"tar")
    monkeypatch.setattr(runner, "BSS_ROOT", fake_bss)
    monkeypatch.setattr(runner, "_git", lambda *args: runner.EXPECTED_COMMIT)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=""))
    with pytest.raises(runner.BSSRunError, match="mexmaca64"):
        runner._verify_third_party()

    # Matching host MEX extension (.mexmaca64) succeeds
    (bss_dir / "replicate_particles.mexmaca64").write_bytes(b"mac-arm-mex")
    info = runner._verify_third_party()
    assert info["mexext"] == "mexmaca64"
    assert info["mex_helper"] == "replicate_particles.mexmaca64"

    # When MATLAB ships a sibling mexext utility (e.g. Intel MATLAB returning mexmaci64),
    # _verify_third_party enforces that exact MATLAB mexext instead of the host default.
    fake_matlab_bin = tmp_path / "matlab_bin"
    fake_matlab_bin.mkdir()
    fake_matlab = fake_matlab_bin / "matlab"
    fake_mexext = fake_matlab_bin / "mexext"
    fake_matlab.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_mexext.write_text("#!/bin/sh\necho mexmaci64\n", encoding="utf-8")

    def fake_run(cmd, *a, **kw):
        if Path(cmd[0]) == fake_mexext:
            return SimpleNamespace(returncode=0, stdout="mexmaci64\n")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(runner.BSSRunError, match="mexmaci64"):
        runner._verify_third_party(fake_matlab)

    (bss_dir / "replicate_particles.mexmaci64").write_bytes(b"mac-x64-mex")
    info_rosetta = runner._verify_third_party(fake_matlab)
    assert info_rosetta["mexext"] == "mexmaci64"
    assert info_rosetta["mex_helper"] == "replicate_particles.mexmaci64"


def test_evaluate_voxel_mapping_on_synthetic_two_element_mesh():
    vm = _load_voxel_module()
    # Two adjacent 4x4x4 cubic hexahedra: [0,4]x[0,4]x[0,4] and [4,8]x[0,4]x[0,4]
    nodes = np.array(
        [
            [0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0],
            [0, 0, 4], [4, 0, 4], [4, 4, 4], [0, 4, 4],
            [8, 0, 0], [8, 4, 0], [8, 0, 4], [8, 4, 4],
        ],
        dtype=np.float64,
    )
    elems = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 8, 9, 2, 5, 10, 11, 6],
        ],
        dtype=np.int64,
    )
    centers = nodes[elems].mean(axis=1)
    # Voxel (2,2,2) lies strictly inside elem 0; voxel (6,2,2) inside elem 1;
    # voxel (4,2,2) sits exactly on the interface x=4 (50/50 crossing voxel)
    grid = np.array([[2, 2, 2], [4, 2, 2], [6, 2, 2]], dtype=np.int64)
    vals = np.array([[20.0, 10_000.0], [30.0, 20_000.0]], dtype=np.float64)

    cls, owner, cls_summary = vm.classify_voxels(nodes, elems, centers, grid, k_candidates=2)
    assert cls.tolist() == [0, 1, 0]
    assert owner[0] == 0 and owner[2] == 1
    assert abs(cls_summary["enclosed_share"] - 2.0 / 3.0) < 1e-12

    ref, inside_frac = vm.compute_volume_reference(
        nodes, elems, centers, grid, vals, cls, owner, n_sub=4, k_candidates=2
    )
    assert np.allclose(inside_frac, 1.0)
    assert np.allclose(ref[0], [20.0, 10_000.0])
    assert np.allclose(ref[1], [25.0, 15_000.0])
    assert np.allclose(ref[2], [30.0, 20_000.0])

    mapped, _ = vm.map_crossing_voxels("nearest", nodes, elems, centers, grid, vals, cls, owner)
    metrics = vm.compute_crossing_nrmse(mapped, ref, nodes, elems, vals, grid, cls, shape=(9, 5, 5))
    # On the 50/50 interface voxel, nearest error is 5 deg (std=5 deg) => NRMSE = 1.0
    assert abs(metrics["all_crossing"]["mean"] - 1.0) < 1e-12
