# Learnable Edge-Wise Delay Alignment for High-Frequency Traffic Flow Forecasting

This repository provides code, training configurations and numerical evidence for the four D6 and D10 tasks at 30 s and 60 s. The 60 fits comprise 36 PDFormer/EDA runs (including the ablations), 12 STID runs and 12 Graph WaveNet runs. The D6 30 s E0/E1 runs serve both the main comparison and the ablation. Persistence and Historical Average are deterministic baselines. See [task definitions](configs/task_protocol.json) and [paper evidence](PAPER_EVIDENCE_MAP.md).

## What you can reproduce

| Goal | Inputs | Entry point |
|---|---|---|
| Check file integrity, settings, paired gains and 780 score rows | Repository and Python | `scripts.verify_release` |
| Redraw Figures 6–10 and recompute Table A3 intervals | Included CSVs and analysis dependencies below | `scripts/plot_paper_figures.py` and `scripts.run_cpu_evidence --section M8` |
| Exercise eight learned variants on CPU | Synthetic examples and training dependencies | `scripts.smoke_test` |
| Rebuild the four tasks and train models | Authorized Caltrans PeMS records and metadata, task-specific features | [Data preparation](data_prep/DATA_PREPARATION.md) and `scripts.train` |
| Evaluate new predictions | Two forecast files with observations and masks | `scripts.evaluate_and_decompose` |
| Re-score historical runs | 60 original forecast arrays | `scripts.rescore_archive` |
| Reconstruct lag distributions | One-hop weights or trusted checkpoints, plus graph assets | `scripts.analyze_lag_weights_c1` |

## Start here

From the directory containing this README, run the following command with Python 3.10 or newer. This check uses only the standard library and runs offline.

```sh
python -B -m scripts.verify_release
```

The verifier checks the file manifest, 60 training configurations, target counts, 780 overall and horizon score rows, paired changes, figure inputs and selected supplementary statistics. It uses the included evidence. For measured accuracy on new predictions, follow the training and evaluation instructions below.

| Task | Valid test targets | PDFormer MAE | EDA MAE | Mean paired reduction |
|---|---:|---:|---:|---:|
| D6 30 s | 4,431,476 | 3.3074 | 3.2143 | 2.81% |
| D6 60 s | 2,178,208 | 5.0400 | 5.0102 | 0.59% |
| D10 30 s | 8,762,001 | 2.3218 | 2.2651 | 2.43% |
| D10 60 s | 4,250,571 | 3.5309 | 3.4646 | 1.87% |

Across 12 same-seed comparisons, EDA reduces MAE in 12 and RMSE in 11. STID has the lowest mean RMSE on D6 60 s. The reference in each reduction is the same-seed PDFormer described in the manuscript. Its semantic neighbors use training-only Euclidean profiles.

## Reproduce the paper figures and statistics

Run from the repository root. The five experimental figures need only Python and Matplotlib and can be redrawn from the included CSVs. The interval command also needs NumPy and SciPy. The user-selected output paths should be outside the release tree to preserve the file inventory.

```sh
python -m pip install matplotlib==3.8.4 numpy==1.26.4 scipy==1.13.1
python scripts/plot_paper_figures.py --output ../figure_reproduction
python -m scripts.run_cpu_evidence --section M8 --output ../resampling_reproduction
```

[Paper evidence map](PAPER_EVIDENCE_MAP.md) locates every table from 3 to 13 and A1 to A13, plus Figures 6-10. Statistics are in physical flow units unless the column explicitly gives a percentage. `[task, seed]` is the unit of a paired comparison. Per-seed relative reductions are averaged with equal weight. For the forecast-interval contribution in Eq. (12), sum the net error reductions across all valid targets per seed before pooling the numerator and denominator across seeds.

## Environment and training

For training, use a fresh Python 3.10 environment with `python -m pip install -r requirements.txt`. Run `python -m scripts.smoke_test` to check one synthetic CPU update, validation, checkpoint restore and prediction for E0 through E5, STID and Graph WaveNet. These diagnostic outputs use eight synthetic stations. Use a CUDA GPU with BF16 support for formal training. Where logged, the original PDFormer and EDA runs record PyTorch 2.1.0+cu121 for D6 30 s and the D10 tasks, and PyTorch 2.8.0+cu128 on an RTX 5090 for D6 60 s. The archived STID and Graph WaveNet runs used PyTorch 2.1.2+cu121 on RTX 4090 D. To match either of these two environments, install the corresponding PyTorch wheel in a separate environment. The D10 30 s seed-42 and seed-100 logs also identify Python 3.10.8, NumPy 1.26.4, SciPy 1.13.1, and tslearn 0.6.4. The recorded environments by run are in `results_evidence/training_environments.csv`. Some legacy version fields are unavailable. The PyTorch and CUDA runtime, BLAS and LAPACK build, and data ordering can affect numerical replay.

The repository includes the inference paths of the formal snapshots and a standalone training launcher. Training takes the observed-only Huber loss on original units, clips gradient norms at 5, selects the minimum observed validation MAE, and evaluates the selected checkpoint once. D6 PDFormer/EDA use frozen paired window permutations. The D10 PDFormer/EDA tasks use the original seeded PyTorch loader shuffle. STID and Graph WaveNet use their frozen baseline-series permutations and keep the final partial batch. The launcher generates the appropriate permutations automatically. The optional `--orders` argument checks an externally supplied matrix. For flow-only verification use `--check-inputs`. Supply both `--features-dir` and `--exact-assets` to require the original eight array files, including the archived LapPE basis. Without exact mode, a valid alternate zero-eigenspace basis is allowed and flagged. Use exact mode when replaying the paper checkpoints. See [Data preparation](data_prep/DATA_PREPARATION.md) for the external assets and their directory layout.

The D6 60 s PDFormer/EDA rows use the formal patience-50 protocol selected after the pilot test evaluation described in Table 7. All three released same-seed pairs for that task use this protocol. The D10 seed-1 configuration files reconstruct training fields from the recorded input configuration and logs.

```sh
python -m scripts.train configs/pdformer_eda/D6_30s_S1_E1.json \
  --data-dir ../paper_inputs/D6_30s --check-inputs
python -m scripts.generate_epoch_orders D6_30s 1 pdformer ../D6_30s_pdformer_seed1.npy
python -m scripts.train configs/pdformer_eda/D6_30s_S1_E1.json \
  --data-dir ../paper_inputs/D6_30s --features-dir ../paper_features/D6_30s \
  --orders ../D6_30s_pdformer_seed1.npy --output ../run_D6_30s_S1_E1
python -m scripts.train configs/stid/D6_30s_S1.json \
  --data-dir ../paper_inputs/D6_30s --output ../run_D6_30s_S1_STID
python -m scripts.train configs/graph_wavenet/D6_30s_S1.json \
  --data-dir ../paper_inputs/D6_30s --features-dir ../paper_features/D6_30s \
  --output ../run_D6_30s_S1_GraphWaveNet
```

For prediction-only evaluation, pass `--checkpoint` to `scripts.train` and use a fresh output directory. A checkpoint must come from a trusted source. Each run produces a summary and a `test_predictions.npz` containing `prediction`, `truth` and the boolean observation `mask` in forecast origin, horizon and station order. The last singleton dimension is accepted by the evaluation scripts.

## Re-score saved predictions

```sh
python -m scripts.evaluate_and_decompose ../run_D6_30s_S1_E0/test_predictions.npz \
  ../run_D6_30s_S1_E1/test_predictions.npz ../paired_D6_30s_S1.csv --seed 1
python -m scripts.run_cpu_evidence --section B1 --section B2 --section B3 --section B4 \
  --data ../paper_inputs --forecasts ../paper_forecasts --output ../cpu_reproduction
python -m scripts.run_cpu_evidence --section C2 --data ../paper_inputs --forecasts ../paper_forecasts \
  --d6-early-metadata ../raw/d06_text_meta_2026_08_27.txt \
  --d6-lane-files ../raw/D6/d06_text_station_raw_2026_09_2[345].txt --output ../complete_lane_reproduction
```

The following command checks the historical archive against the published evidence, including clipping sensitivity and correction terms. It requires all 60 external files. The four extra D6 30 s ablation directories are `E2`, `E3`, `E4` and `E5`. Use the two-file evaluator above for independent retraining runs.

```sh
python -m scripts.rescore_archive --forecasts ../paper_forecasts --output ../archive_replay
```

The `--forecasts` layout is `<task>/<model>/seed<seed>.npz`, with model directories `pdformer`, `eda`, `stid`, and `graph_wavenet`. For exact reproduction use the historical physical-unit arrays and the task fingerprints. A newly trained run can be scored on the same targets with `evaluate_and_decompose.py`. For analysis C1 supply authorized one-hop weight arrays or trusted best checkpoints. Each array is named `D6_30s_S<seed>_<arm>_onehop.npz`, with two length-1288 index vectors `receiver` and `source`, and a `weights` array of shape `(6, 1288, 4)`. Option `--include-e5` also computes the hop-sharing dispersion from E5 weights. For checkpoints, use the same stem without `_onehop`, with extension `.pth`.

```sh
python -m scripts.analyze_lag_weights_c1 --graph ../paper_features/D6_30s \
  --weights-dir ../one_hop_weights --output ../lag_reproduction
python -m scripts.audit_lappe_and_params --d6 ../paper_features/D6_30s \
  --d10 ../paper_features/D10_30s --output ../graph_audit.json
```

To check the original checkpoint files, supply an external directory containing the 60 unmodified files. The verifier reads bytes and compares SHA-256 digests without loading model objects. Use names such as `D6_30s_S1_E0.pth`, `D6_30s_S1_STID.pth` and `D6_30s_S1_Graph_WaveNet.pth`. The second command computes the one-hop statistics for E1, E2 and E5 directly from nine D6 30 s checkpoints.

```sh
python -B -m scripts.verify_release --checkpoints-dir ../checkpoints
python -m scripts.analyze_lag_weights_c1 --graph ../paper_features/D6_30s \
  --checkpoints-dir ../checkpoints --include-e5 --output ../lag_from_checkpoints
```

Archived epoch orders can be regenerated with `scripts.generate_epoch_orders` using the corresponding random generator and environment.

## Evidence and availability

The [paper evidence map](PAPER_EVIDENCE_MAP.md) indexes 51 CSVs under `results_evidence/` covering the four tasks, supporting analyses and graph references. Forecast evaluation covers the four 30 s and 60 s tasks under the paper’s observation and split protocols. Supplementary Section A.4 uses PeMS08 only for road graph connectivity.

Obtain the 30-second lane records and station metadata through [Caltrans PeMS](https://pems.dot.ca.gov/?dnode=pass) with appropriate access. The [data guide](data_prep/DATA_PREPARATION.md) specifies dates, station registration, masks and aggregation. The repository distributes code, configurations, fingerprints and aggregate evidence. Source records, checkpoints, original feature arrays and per-target forecasts are external assets.

`RUN_RECEIPTS.json` records the selected epoch and the configuration, forecast and checkpoint digests for each fit. The authors verified all 60 original checkpoint files against the recorded digests and loaded each state dictionary strictly into its corresponding model. The status `local_verified` describes this archive check. The public package contains the records. The default offline command checks those records and the included evidence. The optional file check above requires the external checkpoints. `SENSITIVITY.json` reports the nonnegative clipping analysis. Replaying a historical PDFormer or EDA model with its exact features requires the original LapPE basis.

The reported metrics use the archived predictions. A CPU check of the first test window for each of the 60 checkpoints confirmed matching targets and masks. CPU predictions differed numerically from the archived GPU outputs. Use the saved prediction arrays to reproduce the original scores exactly.

The original CPU checks used Python 3.9.25, PyTorch 2.8.0, NumPy 1.26.4 and SciPy 1.13.1, with tslearn 0.6.4 for the pattern rebuild. Figure checks used a separate Python 3.12 environment. The CUDA requirements file describes the training target.

## Source code notices

Original package code is under MIT. See the preserved [PDFormer](https://github.com/BUAABIGSCity/PDFormer), [STID](https://github.com/zezhishao/STID), and [LibCity](https://github.com/LibCity/Bigscity-LibCity) notices under `models/`. In the source names `dtw_matrix` and `dtw_delta`, the original interface names are retained. All four high-frequency tasks use train-only Euclidean distances in that interface.
