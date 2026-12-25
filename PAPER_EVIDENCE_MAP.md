# Paper evidence map

**Learnable Edge-Wise Delay Alignment for High-Frequency Traffic Flow Forecasting**

Use the table and figure numbers below to trace results to their sources. [Start with the offline checks](README.md#start-here) for a summary check. The reproduction column identifies the calculation or source. Some calculations require [external inputs](README.md#what-you-can-reproduce).

## Main manuscript

Tables 1 and 2 introduce prior work and notation. Figures 1 through 5 are conceptual illustrations. The implementation of the lag distributions, shifts and geographic aggregation is in `models/PDFormer_EDA.py`. The five experimental plots below are generated from numerical evidence. The script preserves the statistics and comparison directions and uses its own layout.

The three-seed clipping check in the note to A1 is in `SENSITIVITY.json`. Use `scripts.rescore_archive` with the 60 original forecast files to check it, all 780 score rows, the origin-level input to A3, and prediction correction statistics. The script checks the exact archived NPZ digests. For a new fit use `scripts.evaluate_and_decompose` instead.

CSV paths in the following table are relative to `results_evidence/`. Four-task entries use the paper's D6 30 s, D6 60 s, D10 30 s, and D10 60 s definitions. Published roundings are applied in the manuscript. The legacy file stem B2_A8 refers to coverage in Table A11. The legacy M3_table_A3 cost file supports Table A4. The row IDs in the evidence tables preserve the historical experiments.

| Paper item | Evidence | Reproduction entry point |
|---|---|---|
| Table 3. Task sizes and valid targets | `table_03_dataset_sizes.csv` | `data_prep/traffic_state_datatset.py` and `scripts.train --check-inputs` |
| Table 4. Actual output target timestamps | `table_04_split_timestamps.csv` | `Protocol.origins()` in `data_prep/traffic_state_datatset.py` |
| Table 5. Road topology and visible pairs | `table_05_road_graph.csv`, `M5_lap_pe_audit.csv`, `M5_scored_station_lap_pe_audit.csv` | `data_prep.build_graph_and_lappe`, `scripts.audit_lappe_and_params` |
| Table 6(a–b). PDFormer and EDA settings | `table_06_pdformer_eda_settings.csv` | `configs/pdformer_eda/` |
| Section 4.3. External learned baselines | `table_06_external_settings.csv` | `configs/stid/` and `configs/graph_wavenet/`. For STID, use the task-specific node count in each configuration. |
| Table 7. Overall results for six models | `M1_table7.csv`, `M1_appendix_per_seed.csv`, `learned_test_scores_by_seed_and_horizon.csv`, `B4_historical_average.csv`, `B4_historical_average_audit.csv` | `scripts.evaluate_and_decompose`, `scripts.run_cpu_evidence --section B4` and equal-weight seed aggregation |
| Table 8. Six ablation arms | `table_08_ablation_components.csv` | `configs/pdformer_eda/D6_30s_S*_E*.json` and `models/PDFormer_EDA.py` |
| Table 9(a). Ablation results | `table_09a_ablation.csv`, `D6_30s_E0_E5_test_horizons.csv` | `scripts.evaluate_and_decompose`, score each arm on the same observed test targets |
| Table 9(b). Delta learning correction | `table_09b_delta_learning_correction.csv` | `scripts.evaluate_and_decompose`, E3 vs. E1 and E4 vs. E2 separately |
| Table 10. Lead-time gains and first four steps' contribution | `table_10_forecast_steps.csv`, `pdformer_eda_paired_horizons.csv`, `horizon_contributions.csv` | `scripts.evaluate_and_decompose`, Eq. (12) |
| Table 11. Overall correction | `table_11_overall_correction.csv`, `D10_30s_correction_magnitudes.csv` | `scripts.evaluate_and_decompose`, E0 vs. E1 |
| Table 12. Correction by forecast interval | `table_12_correction_by_period.csv` | `scripts.evaluate_and_decompose`, compare H1-H4, H5-H8 and H9-H12 |
| Table 13. Model and Delta parameters | `table_13_ablation_parameters.csv`, `M3_visible_parameter_counts.csv` | `scripts.audit_lappe_and_params`, count visible ordered pairs and trainable parameters |

## Supplementary material

| Paper item | Evidence | Reproduction entry point |
|---|---|---|
| Table A1. Same-seed PDFormer/EDA results | `M1_appendix_per_seed.csv`, `pdformer_eda_paired_horizons.csv` | `scripts.evaluate_and_decompose`, overall 12-step rows |
| Table A2. Per-seed external learned baselines | `M1_appendix_per_seed.csv`, `M1_M2_mae_gains.csv` | `scripts.train` and `scripts.evaluate_and_decompose` |
| Table A3. Stability intervals | `M8_block_bootstrap.csv`, `M8_exploratory_t_intervals.csv`, `M8_origin_aggregates.csv` | `scripts.run_cpu_evidence --section M8` |
| Table A4. D6 30 s historical job records | `table_A04_d6_seed1_job_timing.csv`, `M3_table_A3_d6_seed1_cost_manuscript.csv` | The first file includes job identifiers. The second preserves the corresponding timing and parameter data under its original filename. |
| Table A5. Costs and mean accuracies | `M3_accuracy_capacity_runtime_seed1.csv`, `M3_external_model_epoch_timing.csv`, `training_environments.csv` | Parameter accounting in `scripts.audit_lappe_and_params`. Timing values are archived measurements. |
| Table A6. Ablation correction against E0 | `table_A06_ablation_correction.csv` | `scripts.evaluate_and_decompose`, E0 paired with each of E1-E5 |
| Table A7. One-hop weight dispersion | `table_A07_one_hop_lag_weight_dispersion.csv`, `table_A07_e2_weight_redistribution.csv` | Use `scripts.analyze_lag_weights_c1 --include-e5` for dispersion. The separate seed-1 E2 redistribution statistic averages over 49,218 layer and visible-pair combinations. Its archived L1 distance divided by two gives the redistributed mass. |
| Table A8. Mileage and cross-seed correlations and JS distances | `C1_summary.csv`, `C1_cross_seed.csv`, `C1_distance.csv` | `scripts.analyze_lag_weights_c1` |
| Table A9. Frequencies and correction magnitudes | `table_A09_correction_frequencies.csv` | `scripts.evaluate_and_decompose`, positive and negative changes by observed target |
| Table A10. Time-of-day performance | `B3_time_of_day_summary.csv` | `scripts.run_cpu_evidence --section B3` |
| Table A11. Coverage strata | `B2_A8_coverage_60_80_summary.csv` | `scripts.run_cpu_evidence --section B2`, paper cutoffs 0%, 60% and 80% |
| Table A12. D6 complete declared lanes | `C2_complete_lanes_summary.csv` | `scripts.run_cpu_evidence --section C2`, score the stricter observed subset |
| Table A13. Common-minute targets | `B1_common_minute_summary.csv`, `B1_alignment_receipt.csv` | `scripts.run_cpu_evidence --section B1`, 336 matched origins per district |

## Experimental figures

| Paper item | Evidence | Reproduction entry point |
|---|---|---|
| Figure 6. Seed-paired reductions | `pdformer_eda_paired_horizons.csv`, overall rows | `scripts/plot_paper_figures.py` |
| Figure 7. Seed-wise ablation contrasts | `M6_fig7_fig8a_data.csv`, H=0 | `scripts/plot_paper_figures.py`, every contrast is reference MAE minus candidate MAE |
| Figure 8. Ablation curves and pooled interval shares | `M6_fig7_fig8a_data.csv`, `M6_fig8b_data.csv` | `scripts/plot_paper_figures.py` |
| Figure 9. Lead-time relative reductions | `pdformer_eda_paired_horizons.csv` | `scripts/plot_paper_figures.py`, use physical forecast lead time |
| Figure 10. Four learned-model MAE curves | `M2_curve_data.csv` | `scripts/plot_paper_figures.py`. The companion `M1_M2_mae_gains.csv` distinguishes the mean paired gain from the gain computed from mean errors. |

## Data provenance and additional checks

The [checkpoint verification commands](README.md#re-score-saved-predictions) use external files. The archive audit matched all 60 checkpoint digests in `RUN_RECEIPTS.json` and verified strict model loading. For Tables A7 and A8, the audit recomputed one-hop dispersion directly from nine D6 30 s checkpoints (E1, E2 and E5 across three seeds) and recomputed the mileage and cross-seed statistics for E1 and E2. The separate E2 seed-1 statistic uses all 8,203 visible ordered pairs in each of six layers. Its mean L1 distance from the uniform initialization is 0.156304.

Supplementary Section A.4 uses `M5_benchmark_connectivity_audit.csv` for the PeMS04 and PeMS08 graph references. The [graph guide](data_prep/DATA_PREPARATION.md#benchmark-reference-graphs) identifies the external edge table and the audit command. The forecasting configurations and performance comparisons cover D6 and D10 only.

The early-metadata registration check in Appendix A.4 appears in `D6_early_metadata_subset.csv`. An identity receipt for the 48 core learned-model test forecasts appears in `target_alignment_receipt.csv`. Row counts, physical ground truth alignment and observation masks were checked against the archived records. Graph-derived visible parameter counts are distinct from the parameters actually stored by the dense model. Historical job timings retain their recorded GPU and time definition.
