# Learning to generalize in the tails through active exploration

The method uses model rankings to generate conditional tail candidates, obtains true responses at selected inputs, and retains labels from all levels for cumulative model refinement.

[System requirements](#system-requirements) · [Installation](#installation) · [Quick demo](#quick-demo) · [Reproducibility map](#reproducibility-map) · [Benchmarks](#run-a-benchmark) · [Comparisons](#learning-method-comparisons) · [3D slope](#three-dimensional-slope-application) · [Data](#data) · [Tests](#tests) · [Slope dataset (Zenodo)](https://doi.org/10.5281/zenodo.24022582)

<p align="center">
  <img src="assets/fig1a.png" alt="Method overview" width="96%">
</p>

## Acquisition process

<p align="center">
  <img src="assets/video1.gif" alt="Acquisition process" width="88%">
</p>
<p align="center">
  <em>Conditional exploration and cumulative refinement on the two-sided kink benchmark. Recorded inputs, true responses and five-stage predictions for Supplementary Videos 1–5 are stored in <code>data/supplementary_videos/</code>.</em>
</p>

## Contents

- Five benchmarks: two-sided kink, radial kink, tail kink, hysteretic oscillator and cantilever beam
- Learning-method comparisons and external baseline adapters
- Three-dimensional slope models, sliding-body reconstruction and conditional GED calibration in `slope/`
- Recorded inputs, true responses and model predictions for Supplementary Videos 1–5

## Repository layout

```text
main.py                         benchmark entry point
compare.py                      paired comparison entry point
scripts/                        cross-platform experiment launchers (quick demo, benchmarks, comparisons, GP baselines, ablations, slope)
benchmarks/cases/               response functions and case settings
benchmarks/protocol/            conditional sampling, acquisition and model updates
benchmarks/uncertainty_benchmark/ learning-method comparisons
benchmarks/external_adapters/   external baseline adapters
data/benchmark_results/        benchmark summary tables, per-run tail errors and CPU runtimes
data/common_data/              benchmark samples
data/references/               response thresholds and normalization scales
data/slope_ablation_results/   10-fold 3D slope initial-surrogate ablation tables (M0-M3)
data/supplementary_videos/     video inputs, true responses and five-stage predictions
data/voxel_interpolation_analysis/ crossing-voxel mapping analysis and evaluation script
slope/                         slope code, configurations and model weights
tests/                         unit and protocol verification tests
assets/                        figure panels and acquisition animation
environment.json               recorded experiment environment
requirements.txt               pinned Python dependencies
LICENSE                        MIT licence
```

## System requirements

- **Operating systems**: 64-bit Windows 10/11, macOS or Linux.
- **Software dependencies**: Python 3.11 and the pinned core packages in `requirements.txt` (`numpy==2.3.5`, `scipy==1.16.3`, `scikit-learn==1.7.2`, `torch==2.9.1`, `pandas==2.3.3`, `matplotlib==3.10.7`, `dill>=0.3.6`, `psutil>=5.9`). Additional dependencies for the slope package (`pyyaml>=6.0`, `tqdm>=4.66`, `openpyxl>=3.1`, `pytest>=8.0`) are listed in `slope/requirements.txt`. Optional external baselines require `bmdal_reg` (`af97eec`) for LCMD, an isolated Python 3.11 environment with `OpenTURNS 1.20.post3` and `otak` (`15fa3a6`) for AK-SS, and MATLAB with STK/BSS (`574e083`) for BSS (see [Learning-method comparisons](#learning-method-comparisons)).
- **Tested versions**:
- **Hardware**: No non-standard hardware is required for the five benchmarks, paired comparisons, quick demo, voxel-mapping evaluation, conditional GED fitting, failure-probability calculation or tests; all run on a standard desktop CPU. Training the three-dimensional slope surrogate (`slope/scripts/train_proxy.py`, default `device: cuda:0`) and architecture ablations uses a CUDA-capable GPU in practice, whereas inference with the released fold-1 weights runs on CPU.

## Installation

Use Python 3.11. From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the benchmark dependencies:

```bash
python -m pip install -r requirements.txt
```

Typical installation time on a standard desktop computer with a broadband connection is 2–5 min (mainly downloading PyTorch wheels). The recorded experiment environment is provided in `environment.json`, and `requirements.txt` pins the dependency versions used for the benchmark runs.

PyTorch models select CUDA when available and otherwise use the CPU. Set `DEVICE=cpu` or `DEVICE=cuda` to choose explicitly. Instructions and additional dependencies for the slope models are in [`slope/README.md`](slope/README.md).

## Quick demo

Run a single paired comparison block (`RAND-Replay` vs `OURS-C`) and post-hoc common-tail scoring on the two-sided kink benchmark on CPU:

```bash
python scripts/run_quick_demo.py --case two-sided-kink --device cpu
```

**Expected run time**: typically 15–60 s on a standard desktop CPU (14.3 s measured on an Apple M4 CPU; ~49 s combined for `RAND-Replay` and `OURS-C` on the recorded Windows CPU environment in `data/benchmark_results/comparison_cpu_runtime_summary.csv`).

**Expected output**: checkpoints, query logs, `results.csv`, `summary.json` and `tail_evaluation.json` are written to `results/quick_demo/two-sided-kink/block_000/`, and the post-hoc common-tail summary across rounds 1–4 is printed to standard output (minor numerical differences may occur across platforms and PyTorch versions):

```text
=== Common Tail Evaluation Summary ===
Method                   Round     E_tail        e_5    delta_q     rho_b5
--------------------------------------------------------------------------
RAND-Replay                  1    0.57664    1.59938    0.47116     0.7149
RAND-Replay                  2    0.58088    1.62457    0.47372     0.7209
RAND-Replay                  3    0.55993    1.58978    0.44909     0.5572
RAND-Replay                  4    0.56110    1.59219    0.45451     0.5503
OURS-C                       1    0.01245    0.01787    0.00636     0.9339
OURS-C                       2    0.00957    0.01425    0.00410     0.9802
OURS-C                       3    0.01613    0.02268    0.01389     0.9853
OURS-C                       4    0.00695    0.01106    0.00232     0.9904
```

## Reproducibility map

| Paper item | Entry point | Recorded inputs or outputs |
|---|---|---|
| Benchmarks and closed-loop trajectories (Figs. 1–3) | `main.py`, `scripts/run_benchmarks.py` | `data/common_data/`, `data/references/` |
| Learning-method comparisons (Fig. 4, Table 1, Extended Data Table 1, Supplementary Tables 4–6) | `compare.py`, `scripts/run_comparisons.py`, `scripts/run_gp_baselines.py`, `uncertainty_benchmark.posthoc_evaluation` | `data/benchmark_results/` |
| Three-dimensional slope reliability and interval calibration (Fig. 5, Extended Data Fig. 2, Supplementary Table 12) | `scripts/run_slope_workflow.py`, `slope/scripts/` | `slope/weights/`, [Zenodo dataset](https://doi.org/10.5281/zenodo.24022582) |
| Voxel-mapping evaluation (Supplementary Fig. 6b) | `data/voxel_interpolation_analysis/evaluate_voxel_mapping.py` | `data/voxel_interpolation_analysis/` |
| Initial slope-surrogate ablations (Supplementary Tables 13–14) | `scripts/run_ablations.py`, `slope/scripts/train_proxy.py` | `data/slope_ablation_results/` |
| Supplementary Videos 1–5 | [`data/supplementary_videos/README.md`](data/supplementary_videos/README.md) | `data/supplementary_videos/*.npz`, `assets/video1.gif` |

## Experiment launchers

Scripts under `scripts/` launch each experiment group on Linux, macOS and Windows. Pass `--dry-run` to print resolved commands and query budgets before execution.

| Script | Scope | Example |
|---|---|---|
| `scripts/run_quick_demo.py` | Single-block paired run (`RAND-Replay` vs `OURS-C`) and post-hoc scoring | `python scripts/run_quick_demo.py --case two-sided-kink --device cpu` |
| `scripts/run_benchmarks.py` | Five benchmarks via `main.py` and optional 10x random baselines | `python scripts/run_benchmarks.py --replicates 10 --with-10x-baseline` |
| `scripts/run_comparisons.py` | Paired fixed-budget comparisons, post-hoc evaluation and Holm sign test | `python scripts/run_comparisons.py --blocks 0-9 --device cpu` |
| `scripts/run_gp_baselines.py` | Native GP baselines (`MF-AL`, `AK-SS`, `BSS`) and endpoint scoring | `python scripts/run_gp_baselines.py --methods MF-AL --blocks 0-9` |
| `scripts/run_ablations.py` | 3D slope initial-surrogate ablations (`M0`–`M3` and two-stage vs single-stage) | `python scripts/run_ablations.py --experiment all --dry-run` |
| `scripts/run_slope_workflow.py` | 3D slope training, prediction, GED fitting, failure probability and slip-body steps | `python scripts/run_slope_workflow.py --stage all --use-released-weights --dry-run` |

## Run a benchmark

Inspect the two-sided kink configuration and query budget:

```bash
python main.py two-sided-kink --organisation tail_holdout --stages 4 --replicates 1 --dry-run
```

This command prints the resolved settings and exits before response evaluation or model training.

Run four rounds for one independent replicate:

```bash
python main.py two-sided-kink --organisation tail_holdout --stages 4 --replicates 1 --out results/two-sided-kink
```

The output directory contains:

| File | Content |
|---|---|
| `level_table.csv` | Per-level response thresholds, prediction errors and other recorded scores |
| `aggregate.csv` | Aggregated scores for the run |
| `manifest.json` | Settings, random seed, reference thresholds, query counts and execution environment |

Checkpoints default to `/tmp/protocol_checkpoints`. Set `PROTOCOL_CHECKPOINT_DIR` to a persistent directory to retain them.

Use the following case names with the same entry point:

| Problem | Case name |
|---|---|
| Two-sided kink | `two-sided-kink` |
| Radial kink | `radial-kink` |
| Tail kink | `tail-kink` |
| Hysteretic oscillator | `hysteretic-lab` |
| Cantilever beam | `cantilever_beam_2d` |

Case definitions are in `benchmarks/cases/<case>/problem.py`. Shared sampling and data settings are in `benchmarks/protocol/config.py`, and model recipes are in `benchmarks/protocol/surrogate.py`. To apply the benchmark protocol to a custom problem, add a case definition following the same `problem.py` interface; custom three-dimensional slope volumes and candidate files follow the layout in [`slope/README.md`](slope/README.md). Run `python main.py --help` for available options.

## Learning-method comparisons

The comparison runner uses 1,000 initial training inputs for each analytical problem and the beam, and 5,000 for the oscillator. The oscillator uses componentwise adaptive pCN. The common prediction networks are used for all seven fixed-budget methods.

<p align="center">
  <img src="assets/fig4_learning.png" alt="Learning-method comparison across the five benchmarks" width="96%">
</p>
<p align="center">
  <em>Deep-tail label counts, deepest-band errors and CPU runtimes across the ten methods on the five benchmarks. Per-run and summary tables are stored in <code>data/benchmark_results/</code>.</em>
</p>

Install the LCMD dependency:

```bash
git clone https://github.com/dholzmueller/bmdal_reg.git benchmarks/third_party/bmdal_reg
git -C benchmarks/third_party/bmdal_reg checkout af97eece7a513a2f3603e928c77e9e5d1c9ba7e9
```

Run one paired comparison block:

```bash
python compare.py two-sided-kink --block 0 --device cpu --out results/two-sided-kink/block_000
```

The default methods are `RAND-Replay`, `OURS-C`, `NN-QBC-Var-M5`, `QBC-LCB-k2`, `MC-Dropout-Var-T30`, `LCMD-TP-kgrad-sketch512` and `DIR-LDS-FDS`. Select a subset with `--methods`. Run blocks 0 through 9 for ten repetitions. Each method adds 500 training labels in each of four rounds. Auxiliary committees and dropout networks select queries. The final predictions use the common prediction network. DIR uses LDS and FDS during refinement. For the oscillator, LCMD uses Linear-layer gradients with the recurrent network retained for prediction.

Evaluate the saved common prediction networks on the fixed tail bands after training:

```bash
PYTHONPATH=benchmarks python -m uncertainty_benchmark.posthoc_evaluation two-sided-kink --block-dir results/two-sided-kink/block_000
```

This command reports the five normalized MAEs and their mean. Add `--all-metrics` to also compute the weighted quantile-threshold error (`delta_q`) on the common integration set and within-band Spearman rank correlations across the five tail bands. The module also exposes `paired_sign_test_holm` for the exact two-sided paired sign test with Holm correction across cases. The evaluation labels do not enter acquisition or training.

The files under `benchmarks/cases/*/sweep/` contain the frozen thresholds used by the comparison diagnostic. The separate files under `data/references/` define the common tail evaluation bands.

MF-AL uses the common initial data and fitted initial model saved by the paired runner:

```bash
PYTHONPATH=benchmarks python -m external_adapters.mf_al two-sided-kink --block 0 --shared-block results/two-sided-kink/block_000 --out results/mf-al/two-sided-kink/block_000
```

AK-SS requires an isolated Python environment with Python 3.11, OpenTURNS 1.20.post3, NumPy 1.26.4, SciPy 1.11.4 and psutil. Install `m-balesdent/otak` at version `15fa3a6` under `benchmarks/third_party/otak`. BSS requires MATLAB and the original STK/BSS runtime. Its source is `https://git.code.sf.net/p/kriging/contrib-bss`, version `574e083`. Build the BSS particle-replication helper for the target system.

```bash
PYTHONPATH=benchmarks python -m external_adapters.otak_runner tail-kink --block 0 --out results/ak-ss/tail-kink/block_000
PYTHONPATH=benchmarks python -m external_adapters.bss_cases.runner tail-kink --block 0 --out results/bss/tail-kink/block_000 --matlab /path/to/matlab
```

Evaluate a saved native endpoint with the same tail-error calculation:

```bash
PYTHONPATH=benchmarks python -m external_adapters.evaluate_native two-sided-kink --method MF-AL --run-dir results/mf-al/two-sided-kink/block_000
```

Use `--method AK-SS` or `--method BSS` for their saved endpoints. AK-SS evaluation uses its isolated OpenTURNS environment. BSS evaluation also requires `--matlab /path/to/matlab`.

The native-method limit is 50,000 additional response queries. Initial training labels are counted separately. The tail-kink response is implemented in both native adapters. BSS uses the same original-distribution initial inputs as the fixed-budget runner.

## Three-dimensional slope application

The `slope/` package implements the dual-branch three-dimensional convolutional surrogate, conditional generalized error distribution (GED) calibration, conditional failure-probability evaluation and sliding-body reconstruction across ten random-field slope geometries (`1:0.75` to `1:3.00`).

<p align="center">
  <img src="assets/fig5_slope.png" alt="Three-dimensional random-field slope reliability application" width="96%">
</p>
<p align="center">
  <em>Slope geometries, random-field inputs and displacement responses, factor-of-safety distributions before and after refinement, and conditional failure-probability estimates. Surrogate architecture and interval calibration are shown in <a href="slope/README.md"><code>slope/README.md</code></a>.</em>
</p>

Preview the slope workflow with the released fold-1 weights:

```bash
python scripts/run_slope_workflow.py --stage all --use-released-weights --dry-run
```

Preview the initial-surrogate architecture (`M0`–`M3`) and training-schedule (`50 + 3` vs `53 + 0` epochs) ablation commands:

```bash
python scripts/run_ablations.py --experiment all --dry-run
```

Inspect options for the crossing-voxel mapping script:

```bash
python data/voxel_interpolation_analysis/evaluate_voxel_mapping.py --help
```

Dataset placement, training, inference and ablation details are given in [`slope/README.md`](slope/README.md), [`data/slope_ablation_results/README.md`](data/slope_ablation_results/README.md) and [`data/voxel_interpolation_analysis/README.md`](data/voxel_interpolation_analysis/README.md).

## Data

Benchmark result tables are stored in `data/benchmark_results/`:

- `final_tail_errors.csv`: per-run band-wise errors (`W1`–`W5`), mean tail error (`E_tail`) and acquired tail-label counts across all five benchmarks, ten runs per method and all checkpoints
- `table1_endpoint_summary.csv`, `si_table4_segment_errors.csv`, `si_table5_tail_multiples.csv` and `si_table6_band_spearman.csv`: summary tables matching main-text Table 1 and Supplementary Tables 4–6
- `mc_dropout_*.csv`: MC-Dropout per-run band errors, quantile errors and acquired-label counts for the radial and tail kink problems (dropout 0.1, 30 stochastic forward passes)
- `comparison_cpu_runtime_summary.csv` and `comparison_cpu_runtime_per_run.csv`: CPU runtimes including initial model fitting, acquisition, true-response evaluation and refinement, and excluding initial label generation and common scoring

`data/common_data/` contains the original-distribution, tail and integration samples for the five benchmarks. `data/references/` contains the response thresholds and normalization scales.

`data/slope_ablation_results/` contains the 10-fold paired holdout results (`metric_summary.csv`, `paired_delta_summary.csv`, `fold_metrics.csv`, `fold_paired_deltas.csv`) for the 3D slope initial-surrogate architecture ablation (`M0`–`M3`, 5,000 matched holdout samples). See [`data/slope_ablation_results/README.md`](data/slope_ablation_results/README.md) for variant settings.

`data/voxel_interpolation_analysis/` contains the crossing-voxel mapping comparison across all ten 3D slope geometries (`summary_crossing_voxel_nrmse.csv`, `voxel_classification_by_slope.csv`, `timing_slope_1_2.json`, held-out material points, vector figures in `scene_sources/` and the standalone script `evaluate_voxel_mapping.py`). See [`data/voxel_interpolation_analysis/README.md`](data/voxel_interpolation_analysis/README.md) for protocol details.

`data/supplementary_videos/` contains five NPZ files with 44,000 recorded sample rows, true responses, and predictions from the initial model and four refined models. Its README explains the array fields, and `manifest.json` records shapes and data types.

The three-dimensional slope dataset is archived at https://doi.org/10.5281/zenodo.24022582.

## Tests

Install `pytest` and the `slope` package in editable mode before running all tests:

```bash
python -m pip install pytest
python -m pip install -e "slope[test]"
```

Run the fast unit tests from the repository root:

```bash
python -m pytest tests --ignore=tests/test_end_to_end_smoke.py -q
```

Run the slope package tests:

```bash
python -m pytest slope/tests -q
```

Run reduced-budget training and inference checks across the five benchmarks, paired comparisons, MF-AL, voxel mapping and slope routines:

```bash
python -m pytest tests/test_end_to_end_smoke.py -q
```

To run a smaller subset of the smoke tests, filter by keyword:

```bash
python -m pytest tests/test_end_to_end_smoke.py -k "slope or data" -q
```

Run all 75 tests together from the repository root:

```bash
python -m pytest tests slope/tests -q
```

The five `test_all_seven_methods_and_resume` cases in `tests/test_comparison_release.py` require `benchmarks/third_party/bmdal_reg` and are skipped when that clone is absent.

| Test file | Coverage |
|---|---|
| `tests/test_checkpoint_persistence.py` | Recurrent and MF-AL checkpoint reload in fresh processes |
| `tests/test_comparison_release.py` | Case contracts, QBC tail direction, native budgets and band-error definitions |
| `tests/test_evaluation_and_voxel_mapping.py` | Quantile error `delta_q`, band Spearman correlation, Holm sign test, cross-round deduplication, BSS validation and synthetic voxel mapping |
| `tests/test_mcd_stochastic.py` | MC-Dropout architecture, 30-pass stochastic variance and log-scale decoding |
| `tests/test_mf_optimizer.py` | MF-AL GP optimizer serialization across processes |
| `tests/test_end_to_end_smoke.py` | Reduced-budget training, active exploration, refinement, post-hoc scoring, dataset integrity, voxel mapping and slope pipeline on CPU |
| `slope/tests/test_pipeline.py` | Conditional GED spline round-trip, slope-wise failure probability, fold-1 checkpoint forward passes and `M0`–`M3` ablation variants |

Launcher commands can also be checked in dry-run mode before running experiments:

```bash
python scripts/run_quick_demo.py --dry-run
python scripts/run_benchmarks.py --dry-run
python scripts/run_comparisons.py --dry-run
python scripts/run_gp_baselines.py --dry-run
python scripts/run_ablations.py --experiment all --dry-run
python scripts/run_slope_workflow.py --stage all --use-released-weights --dry-run
```

## Licence

Project code is distributed under the MIT License. The BSS-derived MATLAB files retain LGPL 2.1-or-later, and the DIR routines retain their authors' MIT License. See `LICENSE`, `THIRD_PARTY_NOTICES.md` and `licenses/`.

## Contact

Zongyu Zhang, jznv0338@Leeds.ac.uk; acazzy@163.com; 2017117214@my.swjtu.edu.cn

Kaiwen Liu, kaiwen.liu@queensu.ca
