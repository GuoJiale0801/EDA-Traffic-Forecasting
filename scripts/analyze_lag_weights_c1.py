"""Recompute D6 30 s one-hop lag dispersion, mileage correlations and seed agreement."""

import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.evaluate_and_decompose import write_rows


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 42, 100)
ARMS = ('E1', 'E2')


def sha256(path):
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
        return digest.hexdigest()


def ranks(x):
    _, idx, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[idx]


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else None


def js_distances(a, b):
    mid = (a + b) * .5

    def divergence(p):
        return (p * np.log2(np.where(p > 0, p, 1) / np.where(p > 0, mid, 1))).sum(axis=-1)

    return np.sqrt(np.maximum(0, .5 * (divergence(a) + divergence(b))))


def from_checkpoint(path, receiver, sender, arm):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state, (tuple, list)):
        state = state[0]
    state = state.get('model_state_dict', state.get('state_dict', state.get('model', state)))
    probabilities = []
    for layer in range(6):
        key = f'encoder_blocks.{layer}.st_attn.eda.'
        if arm == 'E5':
            hop = state[key + 'hop_bucket'].numpy()[receiver, sender]
            logits = (state[key + 'prior_hop'].numpy().astype(np.float64) +
                      state[key + 'delta_hop'].numpy().astype(np.float64))[hop]
        else:
            prior = state[key + 'prior_logit'].numpy()[receiver, sender].astype(np.float64)
            delta = state[key + 'delta_logit'].numpy()[receiver, sender].astype(np.float64)
            expected = -np.abs(np.arange(4) - 1) if arm == 'E1' else np.zeros(4)
            if not np.all(prior == expected):
                raise ValueError('The checkpoint lag prior does not match its designated variant')
            logits = prior + delta
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities.append(exp / exp.sum(axis=-1, keepdims=True))
    return np.stack(probabilities)


def load_weights(directory, seed, arm, receiver, sender, from_ckpt):
    name = f'D6_30s_S{seed}_{arm}'
    if from_ckpt:
        values = from_checkpoint(directory / f'{name}.pth', receiver, sender, arm)
    else:
        with np.load(directory / f'{name}_onehop.npz', allow_pickle=False) as z:
            if not np.array_equal(z['receiver'], receiver) or not np.array_equal(z['source'], sender):
                raise ValueError(f'{name}: station-pair ordering differs')
            values = z['weights']
    if values.shape != (6, 1288, 4) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f'{name}: invalid lag distributions')
    np.testing.assert_allclose(values.sum(axis=-1), 1, rtol=0, atol=1e-7)
    return values


def analyze(weights, miles):
    expected = {key: v @ np.arange(4, dtype=float) for key, v in weights.items()}
    distance, cross, dispersion = [], [], []
    mile_ranks = ranks(miles)
    for (seed, arm), values in weights.items():
        std = values.std(axis=1, ddof=0)
        dispersion.append(dict(seed=seed, arm=arm, minimum=float(std.min()), maximum=float(std.max()),
                               mean=float(std.mean())))
    for arm in ARMS:
        for layer in range(6):
            for seed in SEEDS:
                lag = expected[seed, arm][layer]
                distance.append(dict(arm=arm, layer=layer + 1, seed=seed, pairs=len(miles), mean_steps=lag.mean(),
                                     mean_seconds=30 * lag.mean(), pearson=pearson(lag, miles),
                                     spearman=pearson(ranks(lag), mile_ranks)))
            for a, b in combinations(SEEDS, 2):
                va, vb = weights[a, arm][layer], weights[b, arm][layer]
                ra, rb = ranks(expected[a, arm][layer]), ranks(expected[b, arm][layer])
                cross.append(dict(arm=arm, layer=layer + 1, seed_a=a, seed_b=b, pairs=len(miles),
                                  spearman=pearson(ra, rb), mean_js_distance_base2=js_distances(va, vb).mean()))
    return distance, cross, dispersion


def summarize(distance, cross):
    for arm in ARMS:
        for layer in ('all_layers', *range(1, 7)):
            d, c = ([r for r in rows if r['arm'] == arm and (layer == 'all_layers' or r['layer'] == layer)]
                    for rows in (distance, cross))
            output = dict(arm=arm, layer=layer, distance_comparisons=len(d), cross_seed_comparisons=len(c))
            for label, rows, key in [('mean_seconds', d, 'mean_seconds'), ('distance_pearson', d, 'pearson'),
                                     ('distance_spearman', d, 'spearman'), ('cross_seed_spearman', c, 'spearman'),
                                     ('cross_seed_mean_js_distance_base2', c, 'mean_js_distance_base2')]:
                a = np.array([r[key] for r in rows])
                output.update({f'{label}_median': np.median(a), f'{label}_min': a.min(), f'{label}_max': a.max(),
                               f'{label}_positive': int((a > 0).sum())})
            yield output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights-dir', type=Path)
    source.add_argument('--checkpoints-dir', type=Path)
    p.add_argument('--include-e5', action='store_true', help='Also recompute shared-weight dispersion in Table A7')
    args = p.parse_args()
    pins = json.loads((ROOT / 'configs/task_protocol.json').read_text())['D6_30s']['frozen_arrays_sha256']
    for name in ('sh_mx.npy', 'sd_mx.npy'):
        if sha256(args.graph / name) != pins[name]:
            raise ValueError('The graph does not match the frozen D6 road graph')
    receiver, sender = np.where(np.load(args.graph / 'sh_mx.npy', allow_pickle=False).T == 1)
    miles = np.load(args.graph / 'sd_mx.npy', allow_pickle=False).T[receiver, sender].astype(np.float64)
    if len(miles) != 1288 or not np.isfinite(miles).all():
        raise ValueError('Expected 1288 one-hop directed relations')
    arms = (*ARMS, 'E5') if args.include_e5 else ARMS
    weights = {(seed, arm): load_weights(args.weights_dir or args.checkpoints_dir, seed, arm,
                                        receiver, sender, args.checkpoints_dir is not None)
               for arm in arms for seed in SEEDS}
    distance, cross, dispersion = analyze(weights, miles)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('C1_distance.csv', distance), ('C1_cross_seed.csv', cross),
                           ('C1_summary.csv', summarize(distance, cross)), ('one_hop_dispersion.csv', dispersion)]:
        write_rows(args.output / filename, rows)
    print(f'{len(distance)} mileage correlations and {len(cross)} cross-seed comparisons.')


if __name__ == '__main__':
    main()
