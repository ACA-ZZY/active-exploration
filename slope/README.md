# Random Field Analysis

This package contains the dual-branch three-dimensional convolutional surrogate, training and inference routines, sliding-body reconstruction, and conditional generalized error distribution (GED) calculations used for the random-field slope application.

<p align="center">
  <img src="../assets/edfig2_slope_network.png" alt="Dual-branch three-dimensional convolutional surrogate and conditional GED calibration" width="96%">
</p>
<p align="center">
  <em>Dual-branch three-dimensional convolutional surrogate architecture and conditional GED quantile-interval calibration across ten slope ratios.</em>
</p>

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

## Dataset layout

Download the three-dimensional slope dataset from https://doi.org/10.5281/zenodo.24022582 and place the extracted files under `data/external/` (or adjust the paths in `configs/*.yaml`):

```text
data/external/
  datasets/
    Input/                   voxelized random-field input volumes (.npy)
    Label/                   voxelized displacement field labels (.npy)
    Fs.txt                   factor-of-safety (FOS) labels
  surrogate_candidates.csv   subset-simulation candidate predictions for apply_conditional_pfail.py
  predicted_displacement.npy predicted displacement field for build_slip_body.py
  domain_mask.npy            in-slope voxel mask for build_slip_body.py
```

## Training and prediction

```bash
python scripts/train_proxy.py --config configs/proxy_train.yaml
```

Training reads voxel inputs and displacement labels from the `Input` and `Label` directories under `data_root`. The FOS labels are read from `fos_file`. Each checkpoint records the FOS normalization limits. Validation writes paired predictions, true values, errors and slope identities to `fs_eval_pairs.csv` in original FOS units.

```bash
python scripts/predict_proxy.py \
  --checkpoint outputs/kfold/fold_1/fold_1UCN_state_dict.pt \
  --input <input-npy> \
  --output outputs/predictions
```

Legacy full-model files require `--legacy-pickle`. The fold-1 models use FOS normalization limits of 0.5 and 3.5.

```bash
python scripts/predict_proxy.py \
  --checkpoint weights/kfold/refinement/fold_1/fold_1UCN.pt \
  --input <input-npy> \
  --legacy-pickle --fos-min 0.5 --fos-max 3.5
```

Full-model checkpoints are mapped automatically onto `random_field_analysis.models.resunet` when loaded with `--legacy-pickle`, and can be converted to state-dict checkpoints without training.

```bash
python scripts/convert_legacy_checkpoint.py \
  --input weights/kfold/refinement/fold_1/fold_1UCN.pt \
  --output outputs/fold_1_state_dict.pt \
  --fos-min 0.5 --fos-max 3.5
```

The separate `weights/surrogate/5BUCN.pt` file has no recorded FOS normalization metadata. Supply its original training limits explicitly before interpreting its output in FOS units.

## Conditional GED fitting

```bash
python scripts/fit_conditional_ged.py --config configs/conditional_ged.yaml
```

The fitting routine uses the original four-bin anchor estimates, shrinkage, linear smoothing splines and scale multiplier of 1.12. It fits each slope separately on rows after the first 500, with the preceding rows retained for evaluation. Input can be paired `fs_eval_pairs.csv`, `fs_pred.txt` with `fs_error.xlsx`, or `fsV.txt` with `fs_error.xlsx`. Errors are predicted FOS minus true FOS. Explicit slope identities in the paired file are used when available. Input files may use the interleaved slope order.

The output directory is `outputs/conditional_ged/fold_1/Verify/slope_*/ged_params.txt`. Parameters retain the spline knots, coefficients, degrees, bin anchors, counts and scale multiplier used by the inference routine. `--fold-dir` and `--output-dir` select another fold and its destination.

## Conditional failure probabilities

Candidate CSV files contain `slope`, `level` and `y_hat`. Slopes are indexed from 0 to 9. Level 1 is the first conditional subset with original probability 0.1, followed by levels 2 to 5. A wide workbook with columns `subset_0_sim_0` through `subset_4_sim_999` and one row per slope is also accepted.

```bash
python scripts/apply_conditional_pfail.py --config configs/surrogate_sus.yaml
```

This command reads the newly fitted parameters from `outputs/conditional_ged`. To use the released fold-1 parameters, run:

```bash
python scripts/apply_conditional_pfail.py \
  --config configs/surrogate_sus.yaml \
  --conditional-ged-dir weights/conditional_ged \
  --candidate-file <candidate-csv-or-xlsx>
```

For each slope, the routine evaluates the conditional failure probability at every candidate. It selects the first of levels 1 to 4 whose corrected lower-decile threshold reaches FOS 1. If none reaches it, it uses level 4. The selected level mean is multiplied by its original probability, `0.1 ** level`. Separate output files contain candidate probabilities, level summaries, slope estimates and response intervals. The response intervals use the maximum predicted FOS at each of the five recorded levels.

Optional `weight_column` values weight samples within a level. `region_probability_column` supplies the original probability of that level and is constant within its slope and level. A `fold_column` permits several folds in one candidate file, with parameters loaded separately for each fold.

## Sliding-body reconstruction

```bash
python scripts/build_slip_body.py --config configs/slip_body.yaml
```

The procedure processes displacement fields using displacement clustering and basal stable-region connectivity.

## Architecture ablations

`random_field_analysis.models.ablations` and `scripts/train_proxy.py` support the 10-fold initial-surrogate module ablation protocol (`M0`–`M3`) and training-schedule comparison:

- **Architecture variants (`M0`–`M3`)**: `M0` (complete model), `M1` (displacement decoder `SpatialAttention3D` replaced with `Identity`), `M2` (FS `SpatialAttentionPool3D` replaced with `GlobalAveragePool3D`), and `M3` (displacement loss over all valid voxel components via `AllValidDisplacementLoss`, `dis_topk = 1.0`).
- **Training-schedule control**: two-stage (`--epochs 50 --branch-finetune-epochs 3`) vs single-stage (`--epochs 53 --branch-finetune-epochs 0`).

```bash
python scripts/train_proxy.py --config configs/proxy_ablation.yaml --variant M1 --folds 1 --output-root outputs/ablations/M1
```

The 10-fold paired holdout summary tables for `M0`–`M3` (5,000 matched samples) are in [`../data/slope_ablation_results/README.md`](../data/slope_ablation_results/README.md).

## Voxel-mapping analysis

The crossing-voxel evaluation comparing nearest-neighbour, Delaunay linear, thin-plate-spline RBF and cubic RBF mapping across all ten slope geometries (Supplementary Fig. 6b) is documented in [`../data/voxel_interpolation_analysis/README.md`](../data/voxel_interpolation_analysis/README.md), with a standalone evaluation script at `../data/voxel_interpolation_analysis/evaluate_voxel_mapping.py`.

## Tests

Install the test dependencies and run the 16 package tests from `slope/`:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

`tests/test_pipeline.py` covers conditional GED spline serialization, slope-wise failure-probability evaluation, forward passes on the released fold-1 checkpoints, and `M0`–`M3` ablation loss, checkpoint and shared-layer initialization checks.
