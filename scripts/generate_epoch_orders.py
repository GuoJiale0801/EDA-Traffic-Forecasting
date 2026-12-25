"""Build the archived training-window permutation protocol."""

import argparse
from pathlib import Path

import numpy as np

from data_prep.traffic_state_datatset import Protocol, TASKS, SEEDS


def orders_for(protocol, seed, family):
    windows = len(protocol.origins('train'))
    if family == 'baseline' and protocol.task != 'D6_30s':
        rng = np.random.default_rng(seed)
        return np.stack([rng.permutation(windows) for _ in range(100)]).astype(np.int32)
    if family == 'pdformer' and not protocol.task.startswith('D6_'):
        raise ValueError('D10 PDFormer and EDA use the seeded loader during training')

    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(range(windows), batch_size=4, shuffle=True, generator=generator, drop_last=False)
    rows = []
    for _ in range(200):
        # The original loader draws a base seed before consuming its batch sampler.
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        rows.append([idx for batch in loader.batch_sampler for idx in batch])
    return np.asarray(rows, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('seed', type=int, choices=SEEDS)
    parser.add_argument('family', choices=('pdformer', 'baseline'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    orders = orders_for(Protocol(args.task), args.seed, args.family)
    with args.output.open('xb') as stream:
        np.save(stream, orders, allow_pickle=False)
    print(f'{len(orders)} full training-window permutations written.')


if __name__ == '__main__':
    main()
