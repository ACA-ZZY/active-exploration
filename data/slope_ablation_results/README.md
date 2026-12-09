# 3D Slope Initial-Surrogate Architecture Ablation (M0–M3)

This directory contains the 10-fold paired holdout summary tables (5,000 matched samples across ten slope ratios `1:0.75` to `1:3.00`) for the dual-branch three-dimensional convolutional initial-surrogate module ablation (`M0`–`M3`).

## Variant definitions

All four architecture variants share the same 10-fold split of 5,000 random-field slope samples (3,000 training, 1,500 calibration holdout, and 500 formal fold-holdout test samples per fold), paired per-fold initialization on shared layers (split/sampler seed 42, per-fold model seed `42000 + fold`), two-stage training schedule (50 joint epochs + 3 encoder-frozen branch epochs, Adam `lr = 1e-4`), and `GroupDensitySampler(mode="mix", beta=1.5)`:

| Variant | Displacement decoder spatial attention | FS branch pooling | Displacement loss scope |
|---|---|---|---|
| `M0` | Retained (`SpatialAttention3D`) | Attention pooling (`SpatialAttentionPool3D`) | Top 50% largest smoothed absolute component errors (`OHEM`, `topk=0.5`) |
| `M1` | Removed (`Identity`) | Attention pooling (`SpatialAttentionPool3D`) | Top 50% largest smoothed absolute component errors (`OHEM`, `topk=0.5`) |
| `M2` | Retained (`SpatialAttention3D`) | Global average pooling (`GlobalAveragePool3D`) | Top 50% largest smoothed absolute component errors (`OHEM`, `topk=0.5`) |
| `M3` | Retained (`SpatialAttention3D`) | Attention pooling (`SpatialAttentionPool3D`) | All valid voxel components (`AllValidDisplacementLoss`, `topk=1.0`) |

Two-stage (`50 + 3` epochs) vs single-stage (`53 + 0` epochs) training on `M0` is also supported via `--epochs` and `--branch-finetune-epochs`.

## Tenfold holdout summary (mean ± s.d., `n = 5,000`)

Values are 10-fold mean ± sample s.d. across 500 matched holdout test samples per fold (5,000 samples in total across ten slope ratios `1:0.75` to `1:3.00`), matching Supplementary Table 14. Pooled 5,000-sample values are also provided in `metric_summary.csv`.

| Variant | FS MAE | FS RMSE | FS $R^2$ | Displacement vector RMSE mean (m) |
|---|---:|---:|---:|---:|
| `M0` | `0.0314 ± 0.0014` | `0.0405 ± 0.0020` | `0.9899 ± 0.0008` | `0.01687 ± 0.00056` |
| `M1` | `0.0322 ± 0.0016` | `0.0412 ± 0.0017` | `0.9895 ± 0.0010` | `0.01715 ± 0.00072` |
| `M2` | `0.0330 ± 0.0032` | `0.0421 ± 0.0038` | `0.9890 ± 0.0019` | `0.01693 ± 0.00104` |
| `M3` | `0.0319 ± 0.0010` | `0.0410 ± 0.0017` | `0.9897 ± 0.0007` | `0.01715 ± 0.00086` |

## Files

| File | Description |
|---|---|
| `metric_summary.csv` | Pooled and fold-mean ± SD metrics (`fs_mae`, `fs_rmse`, `fs_bias`, `fs_r2`, `disp_mean_rmse_m`, `disp_median_rmse_m`, `disp_p95_rmse_m`) overall, by slope ratio, and by FOS stratum |
| `paired_delta_summary.csv` | Paired same-fold differences (`M1`/`M2`/`M3` minus `M0`) across all metrics and strata |
| `fold_metrics.csv` | Per-fold metrics for each of the 10 folds and four variants |
| `fold_paired_deltas.csv` | Per-fold paired differences relative to `M0` |
| `training_schedule_epoch53.csv` | Tenfold epoch-53 training and validation loss summary for single-stage (`53 + 0`) vs two-stage (`50 + 3`) training on `M0` (Supplementary Table 13) |

## Running the ablations

```bash
# Preview the 3D slope architecture and training-schedule ablation commands
python scripts/run_ablations.py --experiment all --dry-run

# Run a single variant on fold 1 using slope/scripts/train_proxy.py
cd slope && python scripts/train_proxy.py --config configs/proxy_ablation.yaml --variant M1 --folds 1 --output-root outputs/ablations/M1
```
