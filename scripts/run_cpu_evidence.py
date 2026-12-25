"""Recompute the paper's grouped scores, deterministic baselines and intervals."""

import argparse
import csv
from datetime import timedelta
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from data_prep.prepare_flows import lane_grid, metadata_counts, to_minute
from data_prep.traffic_state_datatset import Protocol, TASKS, SEEDS, load_series, station_ids, normalize
from models.deterministic_baselines import historical_average, persistence
from scripts.evaluate_and_decompose import gain, load_forecast, mask_digest, score, validate_pair, write_rows


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('PDFormer', 'EDA', 'STID', 'Graph WaveNet')
STEMS = dict(zip(MODELS, ('pdformer', 'eda', 'stid', 'graph_wavenet')))


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class Task:
    def __init__(self, task, data_root, forecast_root, pins):
        self.protocol = Protocol(task)
        self.directory = data_root / task
        self.forecast_root = forecast_root / task if forecast_root else None
        self.flow, self.mask = load_series(self.directory, self.protocol)
        self.ids = station_ids(self.directory / 'station_ids.csv')
        self.origins = self.protocol.origins('test')
        self.indices = self.origins[:, None] + np.arange(12)
        self.truth, self.test_mask = self.flow[self.indices], self.mask[self.indices]
        self.pins = pins['splits']['test']
        if mask_digest(self.test_mask) != self.pins['mask_sha256']:
            raise ValueError(f'{task}: observed targets differ from the paper')

    def forecast(self, model, seed):
        if self.forecast_root is None:
            raise ValueError('Select --forecasts for prediction-based analyses')
        path = self.forecast_root / STEMS[model] / f'seed{seed}.npz'
        data = load_forecast(path)
        prediction, truth, mask = data
        if (mask_digest(mask) != self.pins['mask_sha256'] or
                mask_digest(truth) != self.pins['truth_sha256'] or
                np.max(abs(truth[mask] - self.truth[mask])) >= 1e-4):
            raise ValueError(f'{self.protocol.task} {model} seed {seed}: mask or truth differs')
        return data


def minute_comparison(fine, native):
    if fine.ids != native.ids or not np.array_equal(fine.origins[::2], 2 * native.origins):
        raise ValueError('The two forecast grids must share station axes and origin times')
    physical_fine = np.array([fine.protocol.start + timedelta(seconds=int(t) * 30)
                              for t in fine.indices[::2, 1::2].ravel()])
    physical_native = np.array([native.protocol.start + timedelta(seconds=int(t) * 60)
                                for t in native.indices[:, :6].ravel()])
    if not np.array_equal(physical_fine, physical_native):
        raise ValueError('The minute targets have different physical timestamps')
    mask = fine.test_mask[::2, ::2] & fine.test_mask[::2, 1::2]
    y = fine.truth[::2, ::2] + fine.truth[::2, 1::2]
    if not np.array_equal(mask, native.test_mask[:, :6]) or not np.array_equal(y[mask], native.truth[:, :6][mask]):
        raise ValueError('Aggregated minute targets or masks differ from the native minute grid')
    details = []
    for seed in SEEDS:
        errors = {'30s_to_60s': {}, 'native_60s': {}}
        for model in ('PDFormer', 'EDA'):
            p, old_y, _ = fine.forecast(model, seed)
            q, minute_y, _ = native.forecast(model, seed)
            total = p[::2, ::2].astype(np.float64) + p[::2, 1::2]
            observed = old_y[::2, ::2].astype(np.float64) + old_y[::2, 1::2]
            if np.max(abs(observed[mask] - minute_y[:, :6][mask])) >= 1e-4:
                raise ValueError('Input minute ground truth differs after inverse standardization')
            errors['30s_to_60s'][model] = total - minute_y[:, :6]
            errors['native_60s'][model] = q[:, :6] - minute_y[:, :6]
        for grid, estimates in errors.items():
            for h in range(7):
                sl = np.s_[:, h - 1:h] if h else np.s_[:, :]
                a, b = (score(estimates[model][sl], mask[sl]) for model in ('PDFormer', 'EDA'))
                details.append(dict(district=fine.protocol.task.split('_')[0], seed=seed, grid=grid,
                                    horizon=f'H{h}' if h else 'ALL6', count=int(mask[sl].sum()),
                                    PD_MAE=a[0], EDA_MAE=b[0], MAE_gain_pct=gain(a[0], b[0]),
                                    PD_RMSE=a[1], EDA_RMSE=b[1], RMSE_gain_pct=gain(a[1], b[1])))
    return details


def mean_minute(rows):
    for district, grid, horizon in dict.fromkeys((r['district'], r['grid'], r['horizon']) for r in rows):
        same = [r for r in rows if (r['district'], r['grid'], r['horizon']) == (district, grid, horizon)]
        yield dict(district=district, grid=grid, horizon=horizon, count=same[0]['count'],
                   **{key: mean(r[key] for r in same) for key in
                      ('PD_MAE', 'EDA_MAE', 'MAE_gain_pct', 'PD_RMSE', 'EDA_RMSE', 'RMSE_gain_pct')})


def grouped_rows(task, mask, label, forecast_errors, group_axis):
    n = int(mask.sum())
    for (model, seed), err in forecast_errors.items():
        mae, rmse = score(err, mask) if n else (None, None)
        yield dict(task=task.protocol.task, group=label, model=model, seed=seed,
                   scored_stations=int(mask.any(axis=(0, 1)).sum()) if group_axis == 'station' else None,
                   test_count=n, test_share_pct=100 * n / task.pins['count'], MAE=mae, RMSE=rmse)


def group_summary(rows, models):
    for task, group in dict.fromkeys((r['task'], r['group']) for r in rows):
        rr = [r for r in rows if (r['task'], r['group']) == (task, group)]
        values = {(r['model'], r['seed']): r for r in rr}
        n = rr[0]['test_count']
        record = dict(task=task, group=group, scored_stations=rr[0]['scored_stations'], test_count=n,
                      test_share_pct=rr[0]['test_share_pct'])
        for model in models:
            for metric in ('MAE', 'RMSE'):
                record[f'{model}_{metric}'] = mean(values[model, s][metric] for s in SEEDS) if n else None
            if model != 'EDA':
                for metric in ('MAE', 'RMSE'):
                    record[f'EDA_vs_{model}_{metric}_gain_pct'] = mean(
                        gain(values[model, s][metric], values['EDA', s][metric]) for s in SEEDS) if n else None
        yield record


def strict_lane_masks(fine, native, lane_files, metadata):
    counts = metadata_counts(metadata)
    lookup = {(fine.protocol.start + timedelta(days=i)).date().isoformat(): counts for i in range(14)}
    available, complete = lane_grid(lane_files, fine.protocol, fine.ids, lookup)
    a60, _ = to_minute(available, np.isfinite(available))
    b60, _ = to_minute(complete, np.isfinite(complete))
    result = {}
    for task, values, strict in [(fine, available, complete), (native, a60, b60)]:
        got = values[task.indices]
        subset = strict[task.indices]
        mask = np.isfinite(subset)
        if (not np.array_equal(np.isfinite(got), task.test_mask) or
                not np.array_equal(got[task.test_mask], task.truth[task.test_mask]) or
                not np.array_equal(subset[mask], task.truth[mask])):
            raise ValueError('Reconstructed lane records differ from the paper test targets')
        result[task.protocol.task] = mask
    return result


def deterministic_scores(task):
    protocol = task.protocol
    scaler = json.loads((task.directory / 'scaler.json').read_text())
    for model, estimate in [('Persistence', persistence(task.flow, task.mask, protocol, scaler['train_mean'])),
                            ('HA', historical_average(task.flow, task.mask, protocol))]:
        truth = task.truth
        if model == 'HA':
            avg, std = scaler['train_mean'], scaler['train_std']
            truth = normalize(task.truth, task.test_mask, avg, std) * std + avg
            if mask_digest(truth) != task.pins['truth_sha256']:
                raise ValueError('Inverse-scaled truth differs from the paper')
        error = estimate - truth
        for h in (0, 1, 6, 12):
            sel = np.s_[:, h - 1:h] if h else np.s_[:, :]
            mask = task.test_mask[sel]
            mae, rmse = score(error[sel], mask)
            yield dict(task=protocol.task, model=model, horizon=f'H{h}' if h else 'ALL12',
                       test_count=int(mask.sum()), MAE=mae, RMSE=rmse)


def interval_rows(origins, paired):
    from scipy.stats import t

    for task in TASKS:
        data = [sorted((r for r in origins if r['task'] == task and int(r['seed']) == seed),
                       key=lambda r: int(r['origin_index'])) for seed in SEEDS]
        n = len(data[0])
        count = np.array([int(r['count']) for r in data[0]])
        sums = np.array([[float(r['net_sum']) for r in seed] for seed in data]).mean(axis=0)
        for rr in data:
            if [int(r['origin_index']) for r in rr] != list(range(n)) or any(
                    int(row['count']) != c for row, c in zip(rr, count)):
                raise ValueError('Three seed origin sets differ')
        rng = np.random.default_rng(20261130)
        for hours in (1, 3, 6):
            length = hours * (3600 // (Protocol(task).seconds * 12))
            starts = rng.integers(n, size=(2000, (n + length - 1) // length, 1))
            ids = ((starts + np.arange(length)) % n).reshape(2000, -1)[:, :n]
            statistic = sums[ids].sum(axis=1) / count[ids].sum(axis=1)
            low, high = np.quantile(statistic, (.025, .975))
            yield 'blocks', dict(case=task, block_hours=hours, mean_gain=sums.sum() / count.sum(), low=low, high=high)
        repeats = [float(r['mae_reduction_pct']) for r in paired if r['task'] == task and r['horizon'] == '0']
        if len(repeats) != 3:
            raise ValueError('Expected exactly three paired overall reductions')
        avg, sd = mean(repeats), stdev(repeats)
        half = float(t.ppf(.975, 2)) * sd / np.sqrt(3)
        yield 'intervals', dict(case=task, mean=avg, sd=sd, low=avg - half, high=avg + half)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--section', choices=('B1', 'B2', 'B3', 'B4', 'C2', 'M8'), action='append', required=True)
    p.add_argument('--data', type=Path)
    p.add_argument('--forecasts', type=Path)
    p.add_argument('--d6-lane-files', type=Path, nargs='+')
    p.add_argument('--d6-early-metadata', type=Path)
    p.add_argument('--evidence', type=Path, default=ROOT / 'results_evidence')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    selected = set(args.section)
    if selected - {'M8'} and not args.data:
        p.error('--data is required for B1-B4 and C2')
    if selected - {'M8', 'B4'} and not args.forecasts:
        p.error('--forecasts is required for the requested paired analyses')
    if 'C2' in selected and (not args.d6_lane_files or not args.d6_early_metadata):
        p.error('C2 requires D6 raw lane records and the August road metadata')
    args.output.mkdir(parents=True, exist_ok=False)
    if 'M8' in selected:
        rows = list(interval_rows(read_rows(args.evidence / 'M8_origin_aggregates.csv'),
                                  read_rows(args.evidence / 'pdformer_eda_paired_horizons.csv')))
        for kind, name in [('blocks', 'M8_block_bootstrap'), ('intervals', 'M8_exploratory_t_intervals')]:
            write_rows(args.output / f'{name}.csv', (r for k, r in rows if k == kind))
    if selected == {'M8'}:
        print('M8: fixed-test-period and paired-seed intervals computed')
        return
    protocol = json.loads((ROOT / 'configs/task_protocol.json').read_text())
    tasks = {t: Task(t, args.data, args.forecasts, protocol[t]) for t in TASKS}
    if 'B1' in selected:
        minute = [r for d in ('D6', 'D10') for r in minute_comparison(tasks[f'{d}_30s'], tasks[f'{d}_60s'])]
        write_rows(args.output / 'B1_common_minute_by_seed.csv', minute)
        write_rows(args.output / 'B1_common_minute_summary.csv', mean_minute(minute))
    strict = strict_lane_masks(tasks['D6_30s'], tasks['D6_60s'], args.d6_lane_files, args.d6_early_metadata) if 'C2' in selected else {}
    coverage, calendar, lanes, baseline = [], [], [], []
    for t, task in tasks.items():
        if 'B4' in selected:
            baseline.extend(deterministic_scores(task))
        if not (selected & {'B2', 'B3'} or t in strict):
            continue
        models = MODELS if 'B3' in selected or t in strict else ('PDFormer', 'EDA')
        forecasts = {(model, seed): task.forecast(model, seed) for model in models for seed in SEEDS}
        common = forecasts['PDFormer', 1]
        for item in forecasts.values():
            validate_pair(common, item)
        errors = {key: value[0] - common[1] for key, value in forecasts.items()}
        if 'B2' in selected:
            train_slots = task.protocol.train_end
            hist = task.mask[:train_slots].sum(axis=0)
            groups = np.where(hist == 0, 0, np.where(5 * hist <= 3 * train_slots, 1,
                                                     np.where(5 * hist <= 4 * train_slots, 2, 3)))
            pair = {key: val for key, val in errors.items() if key[0] in ('PDFormer', 'EDA')}
            for i, group in enumerate(('0%', '(0%,60%]', '(60%,80%]', '(80%,100%]')):
                coverage.extend(grouped_rows(task, task.test_mask & (groups == i), group, pair, 'station'))
        if 'B3' in selected:
            clock = task.protocol.clock(task.indices)
            periods = np.select([(clock >= 25200) & (clock < 36000), (clock >= 36000) & (clock < 57600),
                                 (clock >= 57600) & (clock < 72000)], (0, 1, 2), default=3)
            for i, group in enumerate(('07:00-10:00', '10:00-16:00', '16:00-20:00', '20:00-07:00')):
                calendar.extend(grouped_rows(task, task.test_mask & (periods == i)[..., None], group, errors, 'time'))
        if t in strict:
            lanes.extend(grouped_rows(task, strict[t], 'complete_declared_lanes', errors, 'station'))
        print(f'{t}: verified paired targets and completed selected scores', flush=True)
    for name, rows, models in [('B2_A8_coverage_60_80', coverage, ('PDFormer', 'EDA')),
                               ('B3_time_of_day', calendar, MODELS), ('C2_complete_lanes', lanes, MODELS)]:
        if rows:
            write_rows(args.output / f'{name}_by_seed.csv', rows)
            write_rows(args.output / f'{name}_summary.csv', group_summary(rows, models))
    if baseline:
        write_rows(args.output / 'B4_deterministic_baselines.csv', baseline)


if __name__ == '__main__':
    main()
