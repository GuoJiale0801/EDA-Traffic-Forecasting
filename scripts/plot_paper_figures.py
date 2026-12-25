"""Redraw the five English experimental figures from the evidence CSV files."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
TASKS = ('D6_30s', 'D6_60s', 'D10_30s', 'D10_60s')
SEEDS = (1, 42, 100)
STYLES = (('#24639b', 'o'), ('#bc643d', 's'), ('#328673', '^'), ('#242424', 'D'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def task_name(task):
    district, seconds = task.split('_')
    return district + ' ' + seconds[:-1] + ' s'


def finish(fig, output, name):
    for ext in ('svg', 'png', 'pdf'):
        fig.savefig(output / f'{name}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def ranges(ax, groups):
    for i, values in enumerate(groups):
        ax.hlines(i, min(values), max(values), lw=2, color='.72', zorder=1)
        ax.scatter(mean(values), i, marker='D', s=27, color='black', edgecolors='white',
                   linewidths=.5, zorder=4, label='Mean' if i==0 else None)


def gain_scatter(paired, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.2), layout='constrained', sharey=True)
    for metric, ax in zip(('mae', 'rmse'), axes):
        for seed, (color, marker) in zip(SEEDS, STYLES):
            gain = [float(paired[task, seed, 0][f'{metric}_reduction_pct']) for task in TASKS]
            ax.scatter(gain, range(4), c=color, marker=marker, s=42, label=f'Seed {seed}', zorder=3)
        ax.axvline(0, color='.4', lw=.8)
        ranges(ax, [[float(paired[t,s,0][metric+'_reduction_pct']) for s in SEEDS] for t in TASKS])
        ax.set_yticks(range(4), [task_name(t) for t in TASKS])
        ax.set_xlabel(f'Relative {metric.upper()} reduction (%)')
        ax.grid(alpha=.25)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, ncols=4, fontsize=8, loc='lower right', bbox_to_anchor=(1,1))
    finish(fig, output, 'figure_06')


def ablation_figures(evidence, output):
    contrasts = {(int(r['seed']), int(r['H'])): r for r in rows(evidence / 'M6_fig7_fig8a_data.csv')}
    keys = ('E3_minus_E1', 'E4_minus_E2', 'E4_minus_E3', 'E2_minus_E1', 'E5_minus_E1')
    captions = ('Learn with hop initialization (E3 - E1)', 'Learn with uniform initialization (E4 - E2)',
                'Add hop prior to fixed weights (E4 - E3)', 'Add hop prior to learned weights (E2 - E1)',
                'Replace hop-wise sharing (E5 - E1)')
    fig, ax = plt.subplots(figsize=(8.7, 3.35), layout='constrained')
    for seed, (color, marker) in zip(SEEDS, STYLES):
        ax.scatter([float(contrasts[seed, 0][key]) for key in keys], range(len(keys)), c=color,
                   marker=marker, label=f'Seed {seed}', s=38, zorder=3)
    ax.axvline(0, color='.4', lw=.8)
    ranges(ax, [[float(contrasts[s,0][key]) for s in SEEDS] for key in keys])
    ax.set_yticks(range(len(keys)), captions)
    ax.invert_yaxis()
    ax.set_xlabel('Test MAE reduction (reference minus comparison)')
    ax.grid(alpha=.23)
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1), ncols=4)
    finish(fig, output, 'figure_07')

    leads = [h / 2 for h in range(1, 13)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.7, 3.3), layout='constrained')
    for key, label, (color, marker) in zip(keys, ('Hop initialization', 'Uniform initialization'), STYLES):
        a.plot(leads, [mean(float(contrasts[seed, h][key]) for seed in SEEDS) for h in range(1, 13)],
               color=color, marker=marker, ms=4, label=label)
    a.set(xlabel='Forecast lead time (min)', ylabel='Mean MAE reduction', title='(a) Edge-wise learning')
    shares = rows(evidence / 'M6_fig8b_data.csv')
    for seed, (color, marker) in zip(('1', '42', '100', 'pooled'), STYLES):
        rr = sorted((r for r in shares if r['seed_or_pool'] == seed), key=lambda r: int(r['start_h']))
        b.plot(range(3), [float(r['portion_of_all12_pct']) for r in rr], color=color, marker=marker,
               label='Pooled' if seed == 'pooled' else f'Seed {seed}')
    b.set_xticks(range(3), ['H1-H4', 'H5-H8', 'H9-H12'])
    b.set(ylabel='Share of additional net reduction (%)', title='(b) E1 vs. E5')
    for ax in (a, b):
        ax.axhline(0, color='.4', lw=.8)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.23)
    finish(fig, output, 'figure_08')


def lead_time_figures(paired, curves, output):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8), layout='constrained')
    for task, ax in zip(TASKS, axes.flat):
        leads = [h * int(task.split('_')[1][:-1]) / 60 for h in range(1, 13)]
        for metric, (color, marker) in zip(('mae', 'rmse'), STYLES):
            series = [[float(paired[task, s, h][f'{metric}_reduction_pct']) for h in range(1, 13)] for s in SEEDS]
            if metric == 'mae':
                for values in series:
                    ax.plot(leads, values, color=color, alpha=.23, lw=.9)
            ax.plot(leads, [mean(values) for values in zip(*series)], color=color, marker=marker,
                    label=f'{metric.upper()} mean', ls='-' if metric=='mae' else '--', ms=3)
        ax.set_title(task_name(task), loc='left')
        ax.axhline(0, color='.4', lw=.8)
        ax.grid(alpha=.23)
    for ax in axes[:, 0]:
        ax.set_ylabel('Relative error reduction (%)')
    for ax in axes[-1]:
        ax.set_xlabel('Forecast lead time (min)')
    axes[0, 0].legend(frameon=False, fontsize=8)
    finish(fig, output, 'figure_09')

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8), layout='constrained')
    for task, ax in zip(TASKS, axes.flat):
        rr = sorted((r for r in curves if r['task'] == task), key=lambda r: float(r['lead_minutes']))
        leads = [float(r['lead_minutes']) for r in rr]
        for model, (color, marker), style in zip(('PDFormer', 'EDA', 'STID', 'Graph WaveNet'),
                                                 STYLES, ('--', '-', '-.', ':')):
            y = [float(r[model]) for r in rr]
            ax.plot(leads, y, label=model, color=color, ls=style, marker=marker, ms=3)
            if model != 'PDFormer':
                points = (0, 11) if task.endswith('60s') and model in ('EDA', 'STID') else (0,)
                ax.scatter([leads[i] for i in points], [y[i] for i in points], facecolors='none',
                           edgecolors=color, s=36, zorder=4)
        ax.set_title(task_name(task), loc='left')
        ax.grid(alpha=.23)
    for ax in axes[:, 0]:
        ax.set_ylabel('Test MAE')
    for ax in axes[-1]:
        ax.set_xlabel('Forecast lead time (min)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=4, frameon=False)
    finish(fig, output, 'figure_10')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=ROOT / 'results_evidence')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = {(r['task'], int(r['seed']), int(r['horizon'])): r
             for r in rows(args.evidence / 'pdformer_eda_paired_horizons.csv')}
    gain_scatter(pairs, args.output)
    ablation_figures(args.evidence, args.output)
    lead_time_figures(pairs, rows(args.evidence / 'M2_curve_data.csv'), args.output)
    print('Generated figures 6-10 in PDF, SVG and PNG (five figures).')


if __name__ == '__main__':
    main()
