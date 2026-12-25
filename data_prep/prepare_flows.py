"""Ingest frozen station-grid data or rebuild observed flows from lane records."""

import argparse
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from .traffic_state_datatset import Protocol, fit_scaler, load_series, station_ids


def csv_text(path):
    if path.suffix == '.gz':
        return gzip.open(path, 'rt', encoding='utf-8-sig', newline='')
    return path.open(encoding='utf-8-sig', newline='')


def clock_slot(stamp, protocol, ceil_to_grid):
    seconds = int((stamp - protocol.start).total_seconds())
    slot, remainder = divmod(seconds, protocol.seconds)
    if remainder and not ceil_to_grid:
        raise ValueError(f'Unexpected timestamp phase: {stamp.isoformat()}')
    return slot + bool(remainder)


def lane_grid(files, protocol, ids, metadata_by_day=None):
    """Each source row has a timestamp, station ID, and eight lane triples."""
    if protocol.seconds != 30:
        raise ValueError('First ingest the native 30-second grid')
    pos = {sid: i for i, sid in enumerate(ids)}
    available = np.full((protocol.slots, len(ids)), np.nan, dtype=np.float32)
    complete = np.full_like(available, np.nan) if metadata_by_day is not None else None
    occupancy = np.zeros(available.shape, dtype=np.uint8)
    for path in files:
        # Lane exports place the date before the row clock. Cache parsed slots for all stations.
        slots = {}
        with csv_text(path) as f:
            for row in csv.reader(f):
                if len(row) != 26:
                    raise ValueError(f'Expected 26 fields in {path.name}')
                stamp, sid = row[0], int(row[1])
                if sid not in pos:
                    raise ValueError(f'Station {sid} absent from the frozen station axis')
                if stamp not in slots:
                    value = datetime.strptime(stamp, '%m/%d/%Y %H:%M:%S')
                    if protocol.nodes == 745:
                        slot = int((value - protocol.start).total_seconds()) // 30
                    else:
                        slot = clock_slot(value, protocol, ceil_to_grid=True)
                    day = value.date().isoformat()
                    slots[stamp] = slot, day
                slot, day = slots[stamp]
                if not 0 <= slot < protocol.slots:
                    continue
                col = pos[sid]
                if occupancy[slot, col]:
                    occupancy[slot, col] = 2
                    continue
                occupancy[slot, col] = 1
                values = row[2::3]
                try:
                    measured = [float(x) for x in values if x]
                except ValueError:
                    continue
                if not measured or not all(0 <= x < float('inf') for x in measured):
                    continue
                flow = sum(measured)
                available[slot, col] = flow
                if complete is not None:
                    lanes = metadata_by_day[day].get(sid, 0)
                    if 1 <= lanes <= 8 and all(values[:lanes]) and not any(values[lanes:]):
                        complete[slot, col] = flow
    # The D10 grid ends its first interval at 00:00:14. The raw export
    # starts at midnight and cannot cover that full 30-second interval.
    if protocol.task == 'D10_30s':
        occupancy[0, :] = 0
    available[occupancy != 1] = np.nan
    if complete is not None:
        complete[occupancy != 1] = np.nan
    return available, complete


def metadata_counts(path):
    with csv_text(path) as stream:
        return {int(r['ID']): int(r['Lanes'] or 0) for r in csv.DictReader(stream, delimiter='\t')}


def ingest_atomic(path, protocol, ids):
    """Read a frozen LibCity .dyna with explicit mask and ordered station axis."""
    pos = {sid: i for i, sid in enumerate(ids)}
    flow = np.full((protocol.slots, len(ids)), np.nan, dtype=np.float32)
    seen = np.zeros(flow.shape, dtype=bool)
    slots = {}
    with csv_text(path) as file:
        for r in csv.DictReader(file):
            t, i = r['time'], pos[int(r['entity_id'])]
            if t not in slots:
                slots[t] = clock_slot(datetime.fromisoformat(t), protocol, ceil_to_grid=False)
            k = slots[t]
            if not 0 <= k < protocol.slots or seen[k, i]:
                raise ValueError('Atomic rows contain duplicate or out-of-range stations or times')
            seen[k, i] = True
            flag = int(r['observation_mask'])
            if flag == 1:
                flow[k, i] = float(r['traffic_flow'])
                if not 0 <= flow[k, i] < float('inf'):
                    raise ValueError('Invalid observed flow')
            elif flag != 0:
                raise ValueError('Nonbinary atomic mask')
    if not seen.all():
        raise ValueError('The atomic data must cover every time/station cell')
    return flow, np.isfinite(flow)


def to_minute(flow, mask):
    minute_mask = mask[::2] & mask[1::2]
    minute_flow = np.where(minute_mask, flow[::2] + flow[1::2], np.nan).astype(np.float32)
    return minute_flow, minute_mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('D6_30s', 'D6_60s', 'D10_30s', 'D10_60s'))
    p.add_argument('--stations', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--atomic', type=Path)
    mode.add_argument('--lane-files', type=Path, nargs='+')
    mode.add_argument('--aggregate-from', type=Path)
    p.add_argument('--lane-metadata-map', type=Path, help='JSON mapping ISO dates to declared-lane TSV files')
    args = p.parse_args()
    protocol = Protocol(args.task)
    ids = station_ids(args.stations)
    if len(ids) != protocol.nodes:
        raise ValueError('Station axis size differs from the paper')
    if args.atomic:
        flow, mask = ingest_atomic(args.atomic, protocol, ids)
    elif args.lane_files:
        metadata = None
        if protocol.nodes == 1453:
            if args.lane_metadata_map is None:
                p.error('D10 complete declared lanes require --lane-metadata-map')
            paths = json.loads(args.lane_metadata_map.read_text(encoding='utf-8'))
            metadata = {day: metadata_counts(args.lane_metadata_map.parent / name) for day, name in paths.items()}
        available, complete = lane_grid(args.lane_files, protocol, ids, metadata)
        flow = complete if complete is not None else available
        mask = np.isfinite(flow)
    else:
        if protocol.seconds != 60 or station_ids(args.aggregate_from / 'station_ids.csv') != ids:
            raise ValueError('Minute aggregation requires the matching 30-second station order')
        flow, mask = to_minute(*load_series(args.aggregate_from, Protocol(args.task.replace('60s', '30s'))))
    # Preserve archive storage conventions. The mask determines validity.
    if protocol.seconds == 30:
        flow = np.where(mask, flow, np.float32(0))
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.stations, args.output / 'station_ids.csv')
    np.save(args.output / f'station_flow_{protocol.seconds}s.npy', flow, allow_pickle=False)
    np.save(args.output / 'observation_mask.npy', mask.astype(np.uint8), allow_pickle=False)
    scaler = fit_scaler(flow, mask, protocol.train_end)
    (args.output / 'scaler.json').write_text(json.dumps(scaler, indent=2) + '\n', encoding='utf-8')
    print(f'{args.task}: {int(mask.sum())} observations | {int((mask & (flow == 0)).sum())} true zeros')


if __name__ == '__main__':
    main()
