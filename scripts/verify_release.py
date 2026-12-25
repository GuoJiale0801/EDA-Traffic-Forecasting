"""Check the paper's release files and numerical evidence offline with the standard library."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev, median

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1,42,100)
NAMES = {'E0':'PDFormer','E1':'EDA','STID':'STID','Graph WaveNet':'Graph WaveNet'}
TASKS = ('D6_30s','D6_60s','D10_30s','D10_60s')
E = ROOT/'results_evidence'


def rows(name):
    with (E/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def check(x, y, label, tol=1e-6):
    require(math.isclose(float(x),float(y),rel_tol=0,abs_tol=tol), (label,x,y))


def check_files():
    lines = (ROOT/'SHA256SUMS.txt').read_text().splitlines()
    paths = set()
    for line in lines:
        digest, name = line.split('  ',1)
        file = (ROOT/name).resolve()
        require(ROOT in file.parents and file.is_file() and name not in paths,name)
        require(file.relative_to(ROOT).as_posix() == name, name)
        require(hashlib.sha256(file.read_bytes()).hexdigest() == digest, name)
        paths.add(name)
    # Check the distributed directories independently of Git, including in ZIP downloads.
    managed = {'README.md', 'PAPER_EVIDENCE_MAP.md', 'LICENSE', '.gitignore',
               '.gitattributes', 'requirements.txt', 'RUN_RECEIPTS.json', 'SENSITIVITY.json'}
    for folder in ('configs', 'data_prep', 'models', 'scripts', 'results_evidence'):
        for p in (ROOT / folder).rglob('*'):
            if p.name in ('.DS_Store', 'Thumbs.db') or '__pycache__' in p.relative_to(ROOT).parts:
                continue
            if p.is_file() and p.suffix not in ('.pyc', '.pyo', '.log'):
                managed.add(p.relative_to(ROOT).as_posix())
    require(managed == paths, ('release inventory mismatch', sorted(managed ^ paths)))
    print(f'{len(paths)} release file digests matched.')


def check_evidence_inventory():
    paper = {p.relative_to(E).as_posix() for p in E.rglob('*.csv')}
    require(len(paper) == 51, 'paper inventory')
    mapping = (ROOT / 'PAPER_EVIDENCE_MAP.md').read_text(encoding='utf-8')
    missing = sorted(p for p in paper if f'`{p}`' not in mapping)
    require(not missing, ('missing CSVs in evidence map', missing))
    graphs = rows('M5_benchmark_connectivity_audit')
    for label, expected in [('PeMS04', (307, 12, 237)), ('PeMS08', (170, 1, 170))]:
        matches = [r for r in graphs if r['graph'].split()[0] == label]
        require(len(matches) == 1, label)
        r = matches[0]
        sizes = [int(s) for s in r['component_sizes'].split()]
        require(tuple(int(r[k]) for k in ('nodes','undirected_components','largest_component'))
                == expected == (sum(sizes), len(sizes), max(sizes)), label)
        if label == 'PeMS08':
            require(r['source_sha256'] == '859d68e7583ed4e6016588eaaca494d3ece286dae361614c5c1833017f87eaa7',
                    'PeMS08 edge table fingerprint')
    print('Checked 51 mapped evidence CSVs and both graph references.')


def check_configs(spec):
    expected = set()
    for task in TASKS:
        variants = ['E0','E1','STID','Graph WaveNet']
        if task=='D6_30s':
            variants.extend(['E2','E3','E4','E5'])
        expected.update((task,i,s) for s in SEEDS for i in variants)
    seen = []
    for path in sorted((ROOT/'configs').glob('*/*.json')):
        cfg = json.loads(path.read_text())
        family = path.parent.name
        pd = family=='pdformer_eda'
        st = family=='stid'
        t = cfg['task']
        s = cfg['seed']
        arm = cfg['arm'] if pd else 'STID' if st else 'Graph WaveNet'
        seen.append((t,arm,s))
        require(path.stem==f'{t}_S{s}'+('_'+arm if pd else ''),path)
        args = cfg['model_args']
        n = 745 if t.startswith('D6_') else 1453
        req = dict(nodes=n, family=family, sampling_seconds=int(t.split('_')[1][:-1]),
                   input_window=12, output_window=12, forecast_stride=12,splits=[.6,.2,.2],
                   max_grad_norm=5,amp_dtype='bf16',huber_delta=2,
                   loss='observed_only_physical_unit_huber',selection_metric='observed_valid_mae',
                   max_epochs=200 if pd else 100, batch_size=(4 if n==745 else 1) if pd else 64,
                   patience=(50 if t=='D6_60s' else 15) if pd else None,
                   optimizer='AdamW' if pd else 'Adam',learning_rate=.002 if st else .001,
                   weight_decay=.05 if pd else .0001,lr_scheduler='cosine' if pd else 'MultiStepLR' if st else 'none',
                   order_policy=('frozen_paired_orders' if n==745 else 'seeded_loader_shuffle') if pd else 'frozen_baseline_orders')
        if pd:
            req.update(min_learning_rate=.0001,warmup_initial_lr=1e-6,warmup_epochs=5)
            model = dict(embed_dim=64,skip_dim=256,lape_dim=8,geo_num_heads=4,sem_num_heads=2,
                         t_num_heads=2,enc_depth=6,mlp_ratio=4,drop=0,attn_drop=0,drop_path=.3,
                         far_mask_delta=7,dtw_delta=5,eda_enable=arm!='E0',
                         eda_delta_learn=arm in ('E1','E2','E5'),eda_no_prior=arm in ('E2','E4'),
                         eda_lag_share='hop' if arm=='E5' else 'edge')
            if arm!='E0':
                model.update(eda_L=3,eda_tau=1)
        else:
            ext = next(r for r in rows('table_06_external_settings') if r['model']==arm.replace(' ',''))
            model = json.loads(ext['model_args'])
            if st:
                model.update(num_nodes=n)
                req.update(milestones=[1,50,80],gamma=.5)
        for src, items in [(cfg,req),(args,model)]:
            for k,v in items.items():
                require(src[k]==v,(path,k,src[k],v))
        require(spec[t]['nodes']==n and spec[t]['sampling_seconds']==cfg['sampling_seconds'],t)
    require(set(seen)==expected and len(seen)==60,'run inventory')
    return expected


def check_checkpoint_files(directory, receipts):
    """Hash external checkpoint bytes without deserializing model objects."""
    suffix = {'pdformer_eda': '', 'stid': '_STID', 'graph_wavenet': '_Graph_WaveNet'}
    for filename, receipt in sorted(receipts.items()):
        config = Path(filename)
        path = directory / (config.stem + suffix[config.parent.name] + '.pth')
        require(path.is_file(), ('missing checkpoint', path.name))
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        require(digest.hexdigest() == receipt['checkpoint_sha256'],
                ('checkpoint digest mismatch', path.name))
    print(f'{len(receipts)} external checkpoint files matched the recorded SHA-256 digests.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints-dir', type=Path,
                        help='Also verify the 60 original checkpoint files in this external directory')
    args = parser.parse_args()
    check_files()
    spec = json.loads((ROOT/'configs/task_protocol.json').read_text())
    expected = check_configs(spec)
    receipts = json.loads((ROOT/'RUN_RECEIPTS.json').read_text())
    require(set(receipts)=={p.relative_to(ROOT).as_posix() for p in (ROOT/'configs').glob('*/*.json')}, 'receipts')
    for filename,r in receipts.items():
        require(r['config_sha256']==hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),filename)
        for key in ('checkpoint_sha256','test_npz_sha256'):
            require(len(bytes.fromhex(r[key]))==32,(key,filename))
    require(Counter(r['checkpoint_evidence'] for r in receipts.values()) == {'local_verified': 60},
            'checkpoint inventory')
    require(len({r['checkpoint_sha256'] for r in receipts.values()}) == 60, 'checkpoint identifiers')
    if args.checkpoints_dir is not None:
        check_checkpoint_files(args.checkpoints_dir, receipts)
    else:
        print('Checked 60 checkpoint records. External file hashing requires --checkpoints-dir.')
    by_run = {}
    for filename, receipt in receipts.items():
        cfg = json.loads((ROOT / filename).read_text())
        arm = cfg.get('arm') or {'stid': 'STID', 'graph_wavenet': 'Graph WaveNet'}[cfg['family']]
        key = (cfg['task'], arm, cfg['seed'])
        require(0 <= receipt['best_epoch_recorded'] < cfg['max_epochs'], ('epoch', key))
        by_run[key] = receipt['test_npz_sha256']
    require(set(by_run) == expected, 'forecast runs')
    require(len(set(by_run.values())) == 60, 'forecast digests')
    clipping = json.loads((ROOT/'SENSITIVITY.json').read_text())
    for t,pct in zip(TASKS,[2.82,0.58,2.49,1.83]):
        subset = [r for r in clipping if r['task']==t]
        require(sorted(int(r['seed']) for r in subset)==list(SEEDS),t)
        require(round(mean(float(r['MAE_gain_pct']) for r in subset),2)==pct,t)
    for k,n in [('MAE',12),('RMSE',11)]:
        require(sum(float(r[k+'_gain_pct'])>0 for r in clipping)==n,k)
    check_evidence_inventory()
    data = rows('learned_test_scores_by_seed_and_horizon')
    d = {(r['task'],r['arm'] or r['model'],int(r['seed']),int(r['horizon'])):r for r in data}
    require(len(d)==len(data)==780,'score inventory')
    aligned = set()
    model_arms = {model: arm for arm, model in NAMES.items()}
    for r in rows('target_alignment_receipt'):
        key = (r['task'], model_arms[r['model']], int(r['seed']))
        pins = spec[key[0]]['splits']['test']
        require(key not in aligned and by_run[key] == r['prediction_file_sha256'], ('alignment', key))
        require(int(r['target_count']) == pins['count'] and
                int(r['raw_true_zeros']) == pins['observed_zeros'], ('target counts', key))
        require(r['exact_shared_archived_truth'] == r['exact_shared_mask'] == 'True', ('shared targets', key))
        for metric in ('MAE', 'RMSE'):
            check(r['verified_test_' + metric.lower()], d[key + (0,)][metric], (key, metric))
        aligned.add(key)
    require(aligned == {key for key in expected if key[1] in NAMES}, 'alignment coverage')
    for t,a,s in expected:
        rr = [d[t,a,s,h] for h in range(13)]
        n = sum(int(r['count']) for r in rr[1:])
        require(n==int(rr[0]['count'])==spec[t]['splits']['test']['count'],(t,a,s))
        for k,p in [('MAE',1),('RMSE',2)]:
            v = sum(int(r['count'])*float(r[k])**p for r in rr[1:])/n
            check(v**(1/p),rr[0][k],(t,a,s,k))
    def val(t,a,s,h=0,k='MAE'):
        return float(d[t,a,s,h][k])
    def delta(t,a,b,s,h=0,k='MAE'):
        return 100*(1-val(t,b,s,h,k)/val(t,a,s,h,k))
    def share(t,a,b,seeds,lo,hi):
        def total(i,j):
            return sum((val(t,a,s,h)-val(t,b,s,h))*int(d[t,a,s,h]['count'])
                       for s in seeds for h in range(i,j+1))
        return 100*total(lo,hi)/total(1,12)
    wins = Counter()
    for r in rows('M1_table7'):
        t,k=r['task'],r['metric']
        for a,l in NAMES.items():
            vals=[val(t,a,s,0,k) for s in SEEDS]
            check(mean(vals),r[l+'_mean'],(t,l,k))
            check(stdev(vals),r[l+'_sample_sd'],(t,l,k))
        gains=[delta(t,'E0','E1',s,0,k) for s in SEEDS]
        wins[k]+=sum(x>0 for x in gains)
        check(mean(gains),r['EDA_vs_PDFormer_paired_gain_pct'],(t,k))
        check(stdev(gains),r['EDA_vs_PDFormer_paired_gain_sample_sd_pct'],(t,k))
        best=min(['Persistence','HA',*NAMES.values()],key=lambda m:float(r[m+'_mean' if m in NAMES.values() else m]))
        require(best==r['best_model'],(t,best,r['best_model']))
    require(wins=={'MAE':12,'RMSE':11},wins)
    for r in rows('table_09a_ablation'):
        t,a=r['task'],r['arm']
        for k in ('MAE','RMSE'):
            raw=[val(t,a,s,0,k) for s in SEEDS]
            rel=[delta(t,'E0',a,s,0,k) for s in SEEDS]
            for agg,fn in [('mean',mean),('sd',stdev)]:
                check(fn(raw),r[k.lower()+'_'+agg],(a,k))
                check(fn(rel),r[k.lower()+'_reduction_pct_'+agg],(a,k))
    for r in rows('table_10_forecast_steps'):
        t=r['task']
        for h in (1,6,12):
            check(mean(delta(t,'E0','E1',s,h) for s in SEEDS),r[f'H{h}_mean_MAE_reduction_pct'],(t,h))
        check(share(t,'E0','E1',SEEDS,1,4),r['first_four_steps_share_pct'],t,2e-5)
        print(t,'MAE reduction %.2f%%, pooled H1-H4 %.2f%%' %
              (mean(delta(t,'E0','E1',s) for s in SEEDS),share(t,'E0','E1',SEEDS,1,4)))
    for r in rows('M6_fig8b_data'):
        ss=SEEDS if r['seed_or_pool']=='pooled' else [int(r['seed_or_pool'])]
        check(share(r['task'],'E5','E1',ss,int(r['start_h']),int(r['end_h'])),r['portion_of_all12_pct'],ss,2e-5)
    for r in rows('M6_fig7_fig8a_data'):
        for key in r:
            if '_minus_' in key:
                a,b=key.split('_minus_')
                t,s,h='D6_30s',int(r['seed']),int(r['H'])
                check(val(t,a,s,h)-val(t,b,s,h),r[key],(key,s,h))
    for r in rows('pdformer_eda_paired_horizons'):
        for k in ('MAE','RMSE'):
            check(delta(r['task'],'E0','E1',int(r['seed']),int(r['horizon']),k),r[k.lower()+'_reduction_pct'],k)
    for r in rows('M2_curve_data'):
        for a,l in NAMES.items():
            check(mean(val(r['task'],a,s,int(r['horizon'][1:])) for s in SEEDS),r[l],l)
    for name in ('table_09b_delta_learning_correction','table_11_overall_correction',
                 'table_12_correction_by_period','table_A06_ablation_correction'):
        for r in rows(name):
            check(float(r['effective_A_mean'])-float(r['reverse_B_mean'])-float(r['overshoot_C_mean']),
                  r['net_gain_mean'],name)
    for name in ('B2_A8_coverage_60_80_summary','B3_time_of_day_summary'):
        for t in TASKS:
            rr=[r for r in rows(name) if r['task']==t]
            n=spec[t]['splits']['test']['count']
            require(len(rr)==4 and sum(int(r['test_count']) for r in rr)==n,(name,t))
            for a,l in [('E0','PDFormer'),('E1','EDA')]:
                check(sum(int(r['test_count'])*float(r[l+'_MAE']) for r in rr)/n,
                      mean(val(t,a,s) for s in SEEDS),(name,t,l))
    for name,v in [('C1_cross_seed',.818),('C1_distance',.017)]:
        c=[float(r['spearman']) for r in rows(name) if r['arm']=='E1' and r['layer']=='1']
        require(len(c)==3 and round(median(c),3)==v,name)
    print('PASS: 60 configs, 780 scores, figure inputs, paired gains, strata, corrections and first-layer medians.')


if __name__=='__main__':
    main()
