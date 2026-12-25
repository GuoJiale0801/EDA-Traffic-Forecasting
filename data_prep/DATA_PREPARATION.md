# Data preparation for D6 and D10

The four tasks are D6 from 2026-09-12 through 2026-09-25 (745 stations) and D10 from 2026-05-01 through 2026-05-14 (1,453 stations), at both 30 s and 60 s. Obtain the archived 30 s lane records and corresponding station metadata through authorized Caltrans PeMS access. Use the original timestamps in the source export. Availability of high-frequency historical exports depends on the portal and access level. The standard five-minute portal download cannot reconstruct these high-frequency inputs. Preserve the original source files and verify the generated arrays with `configs/task_protocol.json`. [Caltrans PeMS access](https://pems.dot.ca.gov/?dnode=pass) · [Caltrans data documentation](https://cagov.github.io/caldata-mdsa-caltrans-pems/data/data-transform/)

## Workflow

1. Collect the fourteen daily lane files per district and the dated metadata snapshots listed below.
2. Build one station axis per district. Use separate rules for road attributes and daily lane counts.
3. Construct 30 s flow and observation arrays, keeping observed zeros. Aggregate adjacent pairs to 60 s within each district.
4. Build graph and training-period features. Check all four input sets against `configs/task_protocol.json`.
5. Use the [training and evaluation commands](../README.md#environment-and-training) with the matching task and seed.

## Frozen input format

Each of `paper_inputs/D6_30s`, `paper_inputs/D6_60s`, `paper_inputs/D10_30s`, and `paper_inputs/D10_60s` contains:

| File | Contents |
|---|---|
| `station_flow_30s.npy` or `station_flow_60s.npy` | Float32 matrix ordered by time and frozen station axis. Missing cells store zero at 30 s and NaN at 60 s. The mask alone selects observations. |
| `observation_mask.npy` | Binary mask of the same shape. An observed zero has value 0 and mask 1. |
| `station_ids.csv` | Frozen station axis with a `station_id` column. The order is shared by both granularities and the road-graph arrays. |
| `scaler.json` | `train_mean` and `train_std`, fitted on all valid training-period cells. |


D6 uses the frozen union derived from the August 27 and September 25 metadata and the September flow records. Its roadway attributes are restricted to August 27. D10 uses the frozen 1,453-station list, with 1,182 raw stations and 271 metadata-only stations. D10 road attributes use the first-occurrence May 1-9 records, with later May 12, May 14, and May 27 road attributes excluded. Preserve metadata-only stations, missing road-attribute rows, and the archived axis. The station registration dates and the dates used to select road attributes are distinct.

## Rebuild from licensed files

Run the Bash example from the repository root. Store the fourteen uncompressed daily files per district in `../raw/D6` and `../raw/D10`, named like `d06_text_station_raw_2026_09_12.txt` and `d10_text_station_raw_2026_05_01.txt`. Put the tab-separated station snapshots in `../raw`. Use the same naming convention with `text_meta` in place of `text_station_raw`. D6 needs August 27 and September 25. D10 needs May 1, 7, 8, 9, 12 and 14. The applicable lane count follows the latest available snapshot on or before each date. The road graph uses the earlier dates specified above. The generated lane lookup contains local paths. Keep it outside the repository.

```bash
set -e
python -m data_prep.build_station_axis D6 ../raw/D6 ../raw ../axis/D6
python -m data_prep.build_station_axis D10 ../raw/D10 ../raw ../axis/D10
python -m data_prep.prepare_flows D6_30s --stations ../axis/D6/station_ids.csv \
  --output ../paper_inputs/D6_30s --lane-files ../raw/D6/d06_text_station_raw_2026_09_*.txt
python -m data_prep.prepare_flows D10_30s --stations ../axis/D10/station_ids.csv \
  --output ../paper_inputs/D10_30s --lane-metadata-map ../axis/D10/lanes.json \
  --lane-files ../raw/D10/d10_text_station_raw_2026_05_*.txt
for d in D6 D10; do
  python -m data_prep.prepare_flows "${d}_60s" --stations "../axis/$d/station_ids.csv" \
    --aggregate-from "../paper_inputs/${d}_30s" --output "../paper_inputs/${d}_60s"
  for t in "${d}_30s" "${d}_60s"; do
    python -m data_prep.build_graph_and_lappe "../axis/$d/station_ids.csv" \
      "../paper_features/$t" --metadata "../axis/$d/road.tsv"
    python -m data_prep.pdformer_dataset "$t" "../paper_inputs/$t" "../paper_features/$t"
    python -m scripts.train "configs/pdformer_eda/${t}_S1_E0.json" \
      --data-dir "../paper_inputs/$t" --features-dir "../paper_features/$t" --check-inputs
  done
done
python -m scripts.run_cpu_evidence --section B4 --data ../paper_inputs --output ../deterministic
```

Use fresh output paths. The raw and atomic examples are alternative input routes. The frozen asset check also enforces the NumPy file serialization and station CSV line endings.

## Convert and verify the flow grids

`prepare_flows` accepts the frozen LibCity atomic CSV (`time`, `entity_id`, `traffic_flow`, `observation_mask`) or 26-field lane records (timestamp followed by station and eight flow/occupancy/speed triples). D6 assigns raw records to the current half-minute slot and sums reported valid lane flows. D10 uses complete declared lanes. For raw D10, supply `--lane-metadata-map` with one ISO date key per source date and a path to the applicable metadata TSV relative to the JSON file. In D10 the first 30-second endpoint no earlier than a raw timestamp is used, with endpoints at seconds 14 and 44. Duplicate station-slot records and cells without valid lane reports are masked. D10 omits the partial first interval ending at 00:00:14 on May 1. The complete 30 s grid retains that row with a zero observation mask. Validate rebuilt inputs against the full pinned split fingerprints before using paper run identifiers.

```sh
python -m data_prep.prepare_flows D6_30s --stations ../source/d6_station_ids.csv \
  --atomic ../source/d6_30s.dyna --output ../paper_inputs/D6_30s
python -m data_prep.prepare_flows D6_60s --stations ../source/d6_station_ids.csv \
  --aggregate-from ../paper_inputs/D6_30s --output ../paper_inputs/D6_60s
```

The 60 s series uses nonoverlapping pairs, starting at parent slots 0 and 1. Add both flows and take the logical AND of the two masks. The assigned timestamp is the later parent timestamp, starting at seconds 30 for D6 and 44 for D10. Output units are vehicles per interval. The separate windows use 12 input and 12 output steps and a target stride of 12. Split boundaries are at 60% and 80% of time slots, with history from preceding observed input allowed at a partition boundary. `table_04_split_timestamps.csv` records first and last scored target timestamps. `configs/task_protocol.json` records valid counts, true-zero counts and exact stored mask and inverse-scaled truth hashes for all splits.

## Build graph and training-period features

Group stations by freeway and direction. Link adjacent mainline stations within 3 absolute-postmile miles. Link each non-mainline station to its nearest mainline station within 2 miles. Store an undirected adjacency, physical shortest-path miles, and a shortest-hop matrix. The geographic attention mask permits ordered pairs at hop distance less than seven, including the diagonal. The optional `--relations` path reads a frozen atomic relation CSV (`origin_id`, `destination_id`, `cost`) directly. Use the appropriate frozen relation table or provenance-matched metadata instead of joining later road attributes.

The LapPE is computed from the normalized Laplacian with inverse degree set to zero for isolates. The eight selected columns use zero-based eigenvector indices 1-8. A basis for a repeated eigenvalue can rotate between LAPACK builds. The frozen `lap_mx.npy` gives the exact basis used in training. The semantic and pattern arrays use only the training period. Compute Euclidean distances of mean daily profiles over its first eight complete days, filling a missing profile value with station mean and then the global training mean. Keep five nearest sources. Use a sample of 20,000 fully observed three-step patterns, 16 k-Shape centers, and seed 42 with at most five iterations. Use the archived feature files for bitwise checks against a saved checkpoint.

```sh
python -m data_prep.build_graph_and_lappe ../source/d6_station_ids.csv ../paper_features/D6_30s \
  --metadata ../source/d6_2026_08_27.tsv
python -m data_prep.pdformer_dataset D6_30s ../paper_inputs/D6_30s ../paper_features/D6_30s
```

The graph generator outputs `adj_mx.npy`, `sd_mx.npy`, `sh_mx.npy`, and `lap_mx.npy`. The feature generator outputs `dtw_matrix.npy` (Euclidean distances in the historical model interface) and `pattern_keys.npy`. Each calendar input uses the standardized flow, minute/1,440, and seven weekday indicators. Gaps are filled with the training mean and the score uses the separate observation mask. The minute-of-day index ignores timestamp seconds for both source grids. The D6 complete-lane sensitivity reuses stored predictions and the August 27 station metadata to compute a subset of the original test targets.

## Benchmark reference graphs

Supplementary Section A.4 compares graph connectivity. The archived PeMS04 hop matrix covers 307 stations in 12 connected components. Its largest component has 237 stations. The [ASTGCN PeMS08 edge table](https://github.com/wanhuaiyu/ASTGCN/blob/master/data/PEMS08/distance.csv), treated as undirected, connects all 170 stations in one component.

The archived PeMS08 `distance.csv` has SHA-256 `859d68e7583ed4e6016588eaaca494d3ece286dae361614c5c1833017f87eaa7`. Verify the downloaded bytes before reproducing the reference. The [reference statistics](../results_evidence/M5_benchmark_connectivity_audit.csv) record both source hashes.

```sh
python -m scripts.audit_lappe_and_params --d6 ../paper_features/D6_30s \
  --d10 ../paper_features/D10_30s --pems08-edges ../reference/distance.csv \
  --output ../connectivity_audit.json
```

Add `--pems04-hops ../reference/hops.npy` when the archived PeMS04 matrix is available.
