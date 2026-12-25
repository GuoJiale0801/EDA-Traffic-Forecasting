"""Audit the 60 archived forecast arrays against the paper's numerical evidence on CPU."""
from pathlib import Path
from statistics import mean, stdev
import argparse
import csv
import hashlib
import json
import numpy as np

from scripts.evaluate_and_decompose import load_forecast, mask_digest, correction, score, gain, write_rows

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results_evidence'
STEMS = {'E0': 'pdformer', 'E1': 'eda', 'STID': 'stid', 'Graph WaveNet': 'graph_wavenet'}
SEEDS = (1, 42, 100)


def rows(name):
    with (E / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(a, b, tag, tol=1e-7):
    if abs(float(a)-float(b)) > tol or not np.isfinite([float(a), float(b)]).all():
        raise ValueError(f'{tag}: found {a}, expected {b}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecasts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((ROOT / 'configs/task_protocol.json').read_text())
    pins_by_run = {}
    for name, receipt in json.loads((ROOT/'RUN_RECEIPTS.json').read_text()).items():
        cfg = json.loads((ROOT/name).read_text())
        arm = cfg.get('arm') or {'stid':'STID','graph_wavenet':'Graph WaveNet'}[cfg['family']]
        pins_by_run[cfg['task'],cfg['seed'],arm]=receipt['test_npz_sha256']
    origins = rows('M8_origin_aggregates')
    ref = {(r['task'], int(r['seed']), r['arm'] or r['model'], int(r['horizon'])): r
           for r in rows('learned_test_scores_by_seed_and_horizon')}
    components = {}
    for name in ('table_09b_delta_learning_correction', 'table_11_overall_correction',
                 'table_12_correction_by_period', 'table_A06_ablation_correction'):
        for r in rows(name):
            components[r['task'], r['comparison'], r['period']] = r
    scores, clipped, records = [], [], {}
    for task, cfg in protocol.items():
        pins = cfg['splits']['test']
        for s in SEEDS:
            forecasts = {}
            clipped_scores = {}
            variants = list(STEMS) + (['E2','E3','E4','E5'] if task == 'D6_30s' else [])
            for arm in variants:
                path = args.forecasts / task / STEMS.get(arm, arm) / f'seed{s}.npz'
                if hashlib.sha256(path.read_bytes()).hexdigest()!=pins_by_run[task,s,arm]:
                    raise ValueError(f'File fingerprint differs from the archive: {path.name} {task} {arm}')
                pred, target, mask = load_forecast(path)
                if mask_digest(mask) != pins['mask_sha256'] or mask_digest(target) != pins['truth_sha256']:
                    raise ValueError(f'{path.name} target mismatch for {task} {arm}')
                for h in range(13):
                    sl = slice(h-1, h) if h else slice(None)
                    m = mask[:, sl]
                    a, b = score(pred[:, sl] - target[:, sl], m)
                    row = ref[task, s, arm, h]
                    for key, value in [('MAE', a), ('RMSE', b), ('count', int(m.sum()))]:
                        check(value, row[key], (task, s, arm, h, key))
                    scores.append(dict(row, MAE=a, RMSE=b))
                if arm.startswith('E'):
                    forecasts[arm] = pred
                if arm in ('E0','E1'):
                    clipped_scores[arm] = score(np.maximum(pred, 0) - target, mask)
            expected = sorted((r for r in origins if r['task']==task and int(r['seed'])==s),
                              key=lambda r:int(r['origin_index']))
            if len(expected)!=len(mask):
                raise ValueError('Wrong number of forecast origins')
            errs = [np.abs(forecasts[k].astype(np.float64)-target) for k in ('E0','E1')]
            net = np.where(mask,errs[0]-errs[1],0.).sum(axis=(1,2))
            for i,r in enumerate(expected):
                check(i,r['origin_index'],task)
                check(mask[i].sum(),r['count'],task)
                check(net[i],r['net_sum'],(task,s,i))
            del errs
            clipped.append(dict(task=task, seed=s, **{k+'_gain_pct': gain(x,y) for k,x,y in zip(
                ('MAE','RMSE'),clipped_scores['E0'],clipped_scores['E1'])}))
            for key in components:
                if key[0] != task:
                    continue
                src, dst = key[1].split('_to_')
                sl = slice(None)
                if key[2] != 'ALL12':
                    i,j = (int(x[1:]) for x in key[2].split('-'))
                    sl = slice(i-1,j)
                c = correction(forecasts[src][:,sl], forecasts[dst][:,sl], target[:,sl], mask[:,sl])
                records.setdefault(key, []).append(c)
            del forecasts
        print(task, 'scores, targets and masks verified', flush=True)
    for r in json.loads((ROOT/'SENSITIVITY.json').read_text()):
        actual=next(a for a in clipped if a['task']==r['task'] and a['seed']==int(r['seed']))
        for k in ('MAE_gain_pct','RMSE_gain_pct'):
            check(actual[k],r[k],(r['task'],r['seed'],k))
    for key, rr in records.items():
        for k, prefix in [('A','effective_A'),('B','reverse_B'),('C','overshoot_C'),('G','net_gain')]:
            for stat, fn in [('mean',mean),('sd',stdev)]:
                check(fn(float(x[k]) for x in rr),components[key][prefix+'_'+stat],(key,k,stat))
    for r in rows('table_A09_correction_frequencies'):
        rr = records[r['case'],'E0_to_E1','ALL12']
        for name,k in zip(('toward','reverse','overshoot_given_toward','severe_fraction','net_improved',
                           'mean_abs_move','avg_abs_reverse'),
                          ('same_direction','reverse','conditional_overshoot','severe_overshoot',
                           'net_improved','mean_abs_change','conditional_reverse')):
            check(mean(float(x[k]) for x in rr),r[name],(r['case'],name))
    if len(scores)!=len(ref) or len(scores)!=780 or set(records)!=set(components):
        raise ValueError('Incomplete forecast matrix')
    write_rows(args.output / 'scores.csv', scores)
    write_rows(args.output / 'clipping.csv', clipped)
    write_rows(args.output / 'components.csv', (
        dict(task=t,comparison=c,period=h,seed=s,**item)
        for (t,c,h),rr in records.items() for s,item in zip(SEEDS, rr)))
    print('Verified 780 scores, correction components and frequencies.')
    for t in protocol:
        print(t,'clipped MAE reduction %.2f%%' % mean(r['MAE_gain_pct'] for r in clipped if r['task']==t))


if __name__ == '__main__':
    main()
