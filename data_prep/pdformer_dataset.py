"""Train-only Euclidean semantic features and k-Shape pattern keys."""

import argparse
import json
from pathlib import Path

import numpy as np
from .traffic_state_datatset import Protocol, TASKS, fit_scaler, load_series


def semantic_distances(flow, mask, protocol, global_mean):
    from scipy.spatial.distance import cdist

    slots_per_day = 86400 // protocol.seconds
    days = protocol.train_end // slots_per_day
    shape = (days, slots_per_day, protocol.nodes)
    f = flow[:days * slots_per_day].reshape(shape)
    m = mask[:days * slots_per_day].reshape(shape)
    sums = np.where(m, f, 0).sum(axis=0, dtype=np.float64)
    counts = m.sum(axis=0)
    totals = counts.sum(axis=0)
    means = np.divide(sums.sum(axis=0), totals, out=np.full(protocol.nodes, global_mean), where=totals > 0)
    profiles = np.divide(sums, counts, out=np.broadcast_to(means, sums.shape).copy(), where=counts > 0)
    distance = cdist(profiles.T, profiles.T, metric='euclidean').astype(np.float32)
    np.fill_diagonal(distance, 0)
    return distance


def pattern_centers(flow, mask, protocol, mean, std):
    from tslearn.clustering import KShape

    m = mask[:protocol.train_end]
    candidates = np.flatnonzero(m[:-2] & m[1:-1] & m[2:])
    if candidates.size < 16:
        raise ValueError('Fewer than 16 fully observed training triples')
    pick = np.random.RandomState(42).choice(candidates, min(20000, candidates.size), replace=False)
    time, station = divmod(pick, protocol.nodes)
    patterns = np.stack([flow[time + step, station] for step in range(3)], axis=1)
    patterns = ((patterns - mean) / std).astype(np.float64)[..., None]
    model = KShape(n_clusters=16, max_iter=5, random_state=42).fit(patterns)
    return np.asarray(model.cluster_centers_, dtype=np.float32)


def load_features(directory):
    paths = {'adj_mx': 'adj_mx', 'sh_mx': 'sh_mx', 'pattern_keys': 'pattern_keys',
             'semantic_distances': 'dtw_matrix', 'lap_mx': 'lap_mx'}
    return {key: np.load(Path(directory) / f'{name}.npy', allow_pickle=False) for key, name in paths.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=TASKS)
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    protocol = Protocol(args.task)
    flow, mask = load_series(args.data, protocol)
    scaler = fit_scaler(flow, mask, protocol.train_end)
    mean, std = scaler['train_mean'], scaler['train_std']
    distance = semantic_distances(flow, mask, protocol, mean)
    centers = pattern_centers(flow, mask, protocol, mean, std)
    args.output.mkdir(parents=True, exist_ok=True)
    for key, value in [('dtw_matrix', distance), ('pattern_keys', centers)]:
        with (args.output / f'{key}.npy').open('xb') as stream:
            np.save(stream, value, allow_pickle=False)
    with (args.output / 'scaler.json').open('x', encoding='utf-8') as stream:
        json.dump(scaler, stream, indent=2)


if __name__ == '__main__':
    main()
