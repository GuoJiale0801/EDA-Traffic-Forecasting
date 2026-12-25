"""Audit the Laplacian, graph visibility and EDA parameter accounting."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from data_prep.build_graph_and_lappe import normalized_laplacian


def components(adjacency):
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError('Expected square adjacency')
    undirected = (adjacency != 0) | (adjacency.T != 0)
    np.fill_diagonal(undirected, False)
    n, labels = connected_components(csr_matrix(undirected), directed=False)
    return n, np.sort(np.bincount(labels))[::-1].tolist(), undirected


def count_parameters(nodes, visible, backbone=531165, depth=6, lag_bins=4, hop_bins=7):
    dense = depth * nodes**2 * lag_bins
    visible_delta = depth * visible * lag_bins
    shared = depth * hop_bins * lag_bins
    return dict(backbone=backbone, dense_delta=dense, dense_total=backbone + dense,
                visible_delta=visible_delta, visible_total=backbone + visible_delta,
                hop_shared_delta=shared, hop_shared_total=backbone + shared)


def district_report(adjacency, hops, lappe, observed_station=None):
    n, sizes, graph = components(adjacency)
    isolated = sizes.count(1)
    if hops.shape != graph.shape or lappe.shape != (len(graph), 8):
        raise ValueError('Mismatched station axes')
    if not np.array_equal(hops < 7, shortest_path(graph, directed=False, unweighted=True) < 7):
        raise ValueError('The saved visibility mask differs from the road graph')
    lap = normalized_laplacian(graph.astype(np.float32))
    residual = np.linalg.norm(lap @ lappe.astype(np.float64), axis=0)
    visible = int((hops < 7).sum())
    report = dict(stations=len(graph), undirected_edges=int(graph.sum()) // 2, components=n, isolated=isolated,
                  largest_component=sizes[0], visible_relations=visible, exact_nullity=n - isolated,
                  lap_pe_columns=lappe.shape[1], max_laplacian_residual_2norm=float(residual.max()),
                  **count_parameters(len(graph), visible))
    if observed_station is not None:
        scored = np.asarray(observed_station, dtype=bool).reshape(-1, len(graph)).any(axis=0)
        report.update(scored_stations=int(scored.sum()), near_zero_lappe_norm_count=int(
            (scored & (np.linalg.norm(lappe, axis=1) < 1e-8)).sum()))
    return report


def pems08_reference(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        edges = []
        for index, row in enumerate(reader):
            try:
                edges.append((int(row[0]), int(row[1])))
            except ValueError:
                if index != 0:
                    raise
    adjacency = np.zeros((170, 170), dtype=bool)
    for i, j in edges:
        if not (0 <= i < 170 and 0 <= j < 170):
            raise ValueError('Expected zero-based PeMS08 station indices')
        adjacency[i, j] = True
    return adjacency


def benchmark_report(adjacency):
    count, sizes, _ = components(adjacency)
    return dict(stations=len(adjacency), undirected_components=count,
                largest_component=sizes[0], component_sizes=sizes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--d6', type=Path, required=True, help='D6 frozen geographic features')
    p.add_argument('--d10', type=Path, required=True, help='D10 frozen geographic features')
    p.add_argument('--d6-test-mask', type=Path)
    p.add_argument('--d10-test-mask', type=Path)
    p.add_argument('--pems04-hops', type=Path, help='Archived hop NPY or feature NPZ with hops or sh_mx')
    p.add_argument('--pems08-edges', type=Path, help='ASTGCN reference distance CSV')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    audit = {}
    for district, path, mask in [('D6', args.d6, args.d6_test_mask), ('D10', args.d10, args.d10_test_mask)]:
        graph, hops, lappe = (np.load(path / f'{name}.npy', allow_pickle=False) for name in ('adj_mx', 'sh_mx', 'lap_mx'))
        mask = np.load(mask, allow_pickle=False) if mask else None
        audit[district] = district_report(graph, hops, lappe, mask)
    if args.pems04_hops:
        hops = np.load(args.pems04_hops, allow_pickle=False)
        if isinstance(hops, np.lib.npyio.NpzFile):
            with hops as arrays:
                hops = arrays['hops' if 'hops' in arrays.files else 'sh_mx']
        if hops.shape != (307, 307):
            raise ValueError('Expected the 307-station benchmark reference graph')
        audit['PeMS04_graph_reference'] = benchmark_report(hops == 1)
    if args.pems08_edges:
        audit['PeMS08_ASTGCN_reference'] = benchmark_report(pems08_reference(args.pems08_edges))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
