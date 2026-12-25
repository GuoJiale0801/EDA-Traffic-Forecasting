"""Rebuild the paper's station axis and separate static-road and lane metadata."""
import argparse
import csv
import hashlib
import io
import json
from datetime import timedelta
from pathlib import Path

from data_prep.traffic_state_datatset import Protocol
from data_prep.build_graph_and_lappe import read_metadata

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('district', choices=['D6','D10'])
    ap.add_argument('raw', type=Path)
    ap.add_argument('metadata', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    d6 = args.district == 'D6'
    p = Protocol(args.district + '_30s')
    code = 'd06' if d6 else 'd10'
    snapshots = ['08_27','09_25'] if d6 else ['05_01','05_07','05_08','05_09','05_12','05_14']
    sites, road, lanes = set(), {}, {}
    for date in snapshots:
        path = args.metadata / f'{code}_text_meta_2026_{date}.txt'
        attrs = read_metadata(path)
        sites.update(attrs)
        if date <= ('08_27' if d6 else '05_09'):
            for sid,row in attrs.items():
                road.setdefault(sid,row)
        if not d6:
            lanes['2026-'+date.replace('_','-')] = str(path.resolve())
    dated = {}
    for i in range(14):
        day = (p.start + timedelta(days=i)).date().isoformat()
        path = args.raw / f"{code}_text_station_raw_{day.replace('-','_')}.txt"
        with path.open('rb') as f:
            sites.update(int(line.split(b',',2)[1]) for line in f)
        if lanes:
            dated[day] = lanes[max(d for d in lanes if d <= day)]
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['column','station_id'])
    writer.writerows(enumerate(sorted(sites)))
    raw = stream.getvalue().encode('utf-8')
    pins = json.loads((ROOT/'configs/task_protocol.json').read_text())[p.task]
    if len(sites)!=p.nodes or hashlib.sha256(raw).hexdigest()!=pins['station_axis_sha256']:
        raise ValueError('Station IDs or registration snapshots differ from the paper')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'station_ids.csv').write_bytes(raw)
    with (args.output/'road.tsv').open('w', encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['ID','Abs_PM','Fwy','Dir','Type'],delimiter='\t',extrasaction='ignore')
        writer.writeheader()
        writer.writerows(road.values())
    if dated:
        (args.output/'lanes.json').write_text(json.dumps(dated,indent=2),encoding='utf-8')
    print(p.task, 'verified station axis',len(sites),'road attributes',len(road))


if __name__ == '__main__':
    main()
