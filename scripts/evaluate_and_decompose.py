"""Score physical-unit forecasts and decompose paired absolute-error changes."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


def load_forecast(path):
    with np.load(path, allow_pickle=False) as z:
        p, y, m = (z[key] for key in ('prediction', 'truth', 'mask'))
    if p.ndim == 4 and p.shape[-1] == 1:
        p, y, m = p[..., 0], y[..., 0], m[..., 0]
    if p.ndim != 3 or p.shape[1] != 12 or p.shape != y.shape or p.shape != m.shape:
        raise ValueError('Predictions, truth and masks must share (origins, 12, stations) axes')
    if m.dtype != bool or not np.isfinite(p[m]).all() or not np.isfinite(y[m]).all():
        raise ValueError('Expected boolean masks and finite valid targets and predictions')
    return p, y, m


def mask_digest(mask):
    return hashlib.sha256(mask.tobytes()).hexdigest()


def validate_pair(left, right):
    _, y, mask = left
    _, candidate_y, candidate_mask = right
    if not np.array_equal(mask, candidate_mask) or not np.array_equal(y[mask], candidate_y[mask]):
        raise ValueError('The paired forecasts use different target masks or observed truths')


def score(error, mask):
    selected = error[mask].astype(np.float64)
    if selected.size == 0 or not np.isfinite(selected).all():
        raise ValueError('No finite observed errors in this slice')
    return float(np.abs(selected).mean()), float(np.sqrt(np.mean(selected**2)))


def gain(reference, candidate):
    return 100. * (1. - candidate / reference)


def correction(reference, candidate, truth, mask):
    p, q, y = (x[mask].astype(np.float64) for x in (reference, candidate, truth))
    if p.size == 0:
        raise ValueError('No observed predictions in the selected period')
    e, d = y - p, q - p
    residual, change = abs(e), abs(d)
    toward, reverse = e * d > 0, e * d < 0
    a = np.where(toward, np.minimum(residual, change), 0.)
    b = np.where(~toward, change, 0.)
    c = np.where(toward, np.maximum(change - residual, 0.), 0.)
    g = residual - abs(y - q)
    if not np.allclose(g, a - b - c, rtol=0, atol=1e-10):
        raise ArithmeticError('Correction decomposition identity failed')
    return dict(count=p.size, A=a.mean(), B=b.mean(), C=c.mean(), G=g.mean(), net_sum=g.sum(),
                same_direction=toward.mean(), reverse=reverse.mean(), net_improved=(g > 0).mean(),
                conditional_overshoot=(change[toward] > residual[toward]).mean() if toward.any() else 0.,
                severe_overshoot=(toward & (change > 2 * residual)).mean(),
                mean_abs_change=change.mean(), conditional_reverse=change[reverse].mean() if reverse.any() else 0.)


def period_rows(reference, candidate):
    validate_pair(reference, candidate)
    p, y, mask = reference
    q = candidate[0]
    total = correction(p, q, y, mask)['net_sum']
    periods = [('ALL12', slice(None))]
    periods.extend((f'H{i + 1}', slice(i, i + 1)) for i in range(12))
    periods.extend((f'H{i + 1}-H{i + 4}', slice(i, i + 4)) for i in (0, 4, 8))
    for period, h in periods:
        sl = np.s_[:, h, :]
        m = mask[sl]
        a, b = score((p - y)[sl], m), score((q - y)[sl], m)
        result = correction(p[sl], q[sl], y[sl], m)
        yield dict(period=period, reference_MAE=a[0], candidate_MAE=b[0], MAE_gain_pct=gain(a[0], b[0]),
                   reference_RMSE=a[1], candidate_RMSE=b[1], RMSE_gain_pct=gain(a[1], b[1]),
                   portion_of_overall_net_pct=100 * result['net_sum'] / total if total else None, **result)


def write_rows(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'No rows for {path.name}')
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('reference', type=Path)
    ap.add_argument('candidate', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--seed', type=int, choices=(1, 42, 100), required=True)
    args = ap.parse_args()
    rows = period_rows(load_forecast(args.reference), load_forecast(args.candidate))
    write_rows(args.output, (dict(seed=args.seed, **row) for row in rows))


if __name__ == '__main__':
    main()
