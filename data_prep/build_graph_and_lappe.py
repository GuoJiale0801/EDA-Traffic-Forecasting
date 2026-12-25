"""Build the geographic graph, hop matrix, physical distances and LapPE."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import shortest_path

from .traffic_state_datatset import station_ids


def read_metadata(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return {int(row['ID']): row for row in csv.DictReader(stream, delimiter='\t')}


def road_links(ids, attributes):
    groups = defaultdict(lambda: ([], []))
    for sid in ids:
        row = attributes.get(sid)
        if row is not None and row.get('Abs_PM'):
            main, other = groups[row['Fwy'], row['Dir']]
            (main if row['Type'] == 'ML' else other).append((float(row['Abs_PM']), sid))
    for main, other in groups.values():
        main.sort()
        for (left, a), (right, b) in zip(main, main[1:]):
            if right - left <= 3.:
                yield a, b, right - left
        if main:
            postmiles = np.array([mile for mile, _ in main])
            for mile, a in other:
                near = np.argmin(abs(postmiles - mile))
                gap = abs(float(postmiles[near]) - mile)
                if gap <= 2.:
                    yield a, main[near][1], gap


def atomic_links(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            yield int(row['origin_id']), int(row['destination_id']), float(row['cost'])


def normalized_laplacian(adjacency):
    degree = adjacency.sum(axis=1)
    inv_root = np.zeros(len(degree), dtype=np.float64)
    good = degree > 0
    inv_root[good] = 1 / np.sqrt(degree[good])
    return np.eye(len(degree), dtype=np.float64) - inv_root[:, None] * adjacency * inv_root[None, :]


def build_graph(ids, links):
    n = len(ids)
    position = {sid: index for index, sid in enumerate(ids)}
    adjacency = np.zeros((n, n), dtype=np.float32)
    road = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(road, 0.)
    for source, target, miles in links:
        i, j = position[source], position[target]
        if i == j or adjacency[i, j] or not np.isfinite(miles) or miles < 0:
            raise ValueError('Invalid or repeated undirected road link')
        adjacency[i, j] = adjacency[j, i] = 1.
        road[i, j] = road[j, i] = max(miles, .001)
    hops = shortest_path(adjacency, directed=False, unweighted=True)
    hops = np.minimum(hops, 511).astype(np.float32)
    distance = shortest_path(road, directed=False).astype(np.float32)
    lap = normalized_laplacian(adjacency)
    eigenvalues, basis = eigh(lap, subset_by_index=(1, 8))
    for v in basis.T:
        if v[np.argmax(abs(v))] < 0:
            v *= -1
    return {'adj_mx': adjacency, 'sd_mx': distance, 'sh_mx': hops,
            'lap_mx': basis.astype(np.float32)}, eigenvalues


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stations', type=Path)
    p.add_argument('output', type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--metadata', type=Path, help='District-specific paper road metadata snapshot')
    source.add_argument('--relations', type=Path, help='Frozen atomic relation CSV')
    args = p.parse_args()
    ids = station_ids(args.stations)
    links = atomic_links(args.relations) if args.relations else road_links(ids, read_metadata(args.metadata))
    arrays, eigenvalues = build_graph(ids, links)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        with (args.output / f'{name}.npy').open('xb') as stream:
            np.save(stream, array, allow_pickle=False)
    print(f'Stations: {len(ids)} | Visible ordered relations: {(arrays["sh_mx"] < 7).sum()}')
    print('Selected normalized-Laplacian eigenvalues:', eigenvalues)


if __name__ == '__main__':
    main()
