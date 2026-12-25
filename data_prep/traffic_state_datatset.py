"""Mask-aware chronological window and normalization primitives."""

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


TASKS = ('D6_30s', 'D6_60s', 'D10_30s', 'D10_60s')
SEEDS = (1, 42, 100)


@dataclass(frozen=True)
class Protocol:
    task: str

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f'Unknown paper task: {self.task}')

    @property
    def seconds(self):
        return int(self.task.split('_')[1][:-1])

    @property
    def nodes(self):
        return 745 if self.task.startswith('D6_') else 1453

    @property
    def start(self):
        anchor = (datetime(2026, 9, 12) if self.nodes == 745 else datetime(2026, 5, 1, 0, 0, 14))
        return anchor + timedelta(seconds=self.seconds - 30)

    @property
    def slots(self):
        return 14 * 86400 // self.seconds

    @property
    def train_end(self):
        return self.slots * 6 // 10

    @property
    def valid_end(self):
        return self.slots * 8 // 10

    def origins(self, split):
        lo, hi = {'train': (12, self.train_end), 'valid': (self.train_end, self.valid_end),
                  'test': (self.valid_end, self.slots)}[split]
        return np.arange(lo, hi - 11, 12, dtype=np.int32)

    def clock(self, slots):
        start_seconds = self.start.hour * 3600 + self.start.minute * 60 + self.start.second
        return (start_seconds + np.asarray(slots) * self.seconds) % 86400


def station_ids(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        ids = [int(r['station_id']) for r in csv.DictReader(stream)]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate station IDs')
    return ids


def normalize(values, mask, mean, std):
    values = np.asarray(values, dtype=np.float32)
    return (np.where(mask, values, mean) - mean) / std


def fit_scaler(flow, mask, train_end):
    total, total_sq, count = 0., 0., 0
    for left in range(0, train_end, 256):
        sl = slice(left, min(left + 256, train_end))
        values = flow[sl][np.asarray(mask[sl], dtype=bool)].astype(np.float64)
        count += values.size
        total += float(values.sum())
        total_sq += float(np.dot(values, values))
    if count == 0:
        raise ValueError('No observed training values')
    mean = total / count
    return {'train_mean': mean, 'train_std': max((total_sq / count - mean * mean)**0.5, 1e-6),
            'train_observed_count': count}


def load_series(directory, protocol):
    directory = Path(directory)
    flow = np.load(directory / f'station_flow_{protocol.seconds}s.npy', mmap_mode='r', allow_pickle=False)
    mask = np.load(directory / 'observation_mask.npy', mmap_mode='r', allow_pickle=False)
    if flow.shape != mask.shape or flow.shape != (protocol.slots, protocol.nodes):
        raise ValueError(f'{protocol.task}: incorrect flow or observation mask shape')
    if not np.isin(mask, [0, 1]).all():
        raise ValueError('Observation mask must be binary')
    return flow, np.asarray(mask, dtype=bool)
