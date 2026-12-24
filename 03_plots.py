"""Figures and tables from results/*.csv + weights.  python 03_plots.py"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tasks
from zoo import INDICATORS, RESULTS, ZooClassifier, device, load_model

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'M0_official': '#8a8f98', 'M1_control': '#3b5b92', 'M2_periodic': '#e07b00', 'M3_steps': '#2f9e6f',
       'M4_missing': '#8e44ad', 'M4b_missing_noind': '#c9a0dc', 'ref_hgb': '#222222', 'ref_logreg': '#999999'}
LABEL = {'M0_official': 'M0 official dump', 'M1_control': 'M1 control', 'M2_periodic': 'M2 +periodic',
         'M3_steps': 'M3 +steps', 'M4_missing': 'M4 +missing (+indicators)', 'M4b_missing_noind': 'M4b +missing (no indicators)',
         'ref_hgb': 'HistGradientBoosting', 'ref_logreg': 'LogReg (mean-imp.)'}
ZOO_ORDER = ['M1_control', 'M2_periodic', 'M3_steps', 'M4_missing']
ALL_ORDER = ['M0_official', 'M1_control', 'M2_periodic', 'M3_steps', 'M4_missing', 'M4b_missing_noind', 'ref_hgb', 'ref_logreg']


def decision_maps(n_train=80, seed=0, models=ZOO_ORDER, tasks_=('moons', 'xor', 'checkerboard', 'stripes', 'spiral')):
    dev = device()
    nets = {m: ZooClassifier(load_model(m, seed, dev), dev, INDICATORS[m]) for m in models}
    fig, axes = plt.subplots(len(tasks_), len(models), figsize=(2.6 * len(models), 2.5 * len(tasks_)))
    g = np.linspace(0, 1, 60)
    for i, t in enumerate(tasks_):
        rng = np.random.default_rng(7 + i)
        X_tr, y_tr, X_te, y_te = tasks.toy_split(t, n_train, rng)
        lo, hi = X_tr.min(0) - 0.1 * np.ptp(X_tr, 0), X_tr.max(0) + 0.1 * np.ptp(X_tr, 0)
        gx, gy = np.meshgrid(lo[0] + g * (hi[0] - lo[0]), lo[1] + g * (hi[1] - lo[1]))
        grid = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
        for j, m in enumerate(models):
            p = nets[m].fit(X_tr, y_tr).predict_proba(grid)[:, 1].reshape(gx.shape)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y_te, nets[m].predict_proba(X_te)[:, 1])
            ax = axes[i, j]
            ax.imshow(p, extent=[lo[0], hi[0], lo[1], hi[1]], origin='lower', cmap='coolwarm', vmin=0, vmax=1, aspect='auto', alpha=.85)
            ax.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, cmap='coolwarm', edgecolor='k', s=14, linewidth=.5)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(.03, .03, f'AUC {auc:.2f}', transform=ax.transAxes, fontsize=8, bbox=dict(fc='w', ec='none', alpha=.8))
            if i == 0:
                ax.set_title(LABEL[m], fontsize=9)
            if j == 0:
                ax.set_ylabel(t)
    fig.suptitle(f'Same {n_train} points, four priors: what each model infers', y=1.0)
    fig.tight_layout()
    fig.savefig(RESULTS / 'fig_decision_maps.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def toy_heatmap():
    df = pd.read_csv(RESULTS / 'toy.csv')
    df = df[df.model.isin(ALL_ORDER)]
    piv = df.groupby(['task', 'model']).auc.mean().unstack('model')[[m for m in ALL_ORDER if m in df.model.unique()]]
    fig, ax = plt.subplots(figsize=(1.3 * piv.shape[1] + 2, 0.55 * len(piv) + 1.5))
    im = ax.imshow(piv.values, cmap='viridis', vmin=0.5, vmax=1.0, aspect='auto')
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([LABEL[m].replace(' ', '\n', 1) for m in piv.columns], fontsize=8)
    ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ctl = piv.iloc[i].get('M1_control', np.nan)
            d = piv.iloc[i, j] - ctl
            ax.text(j, i, f'{piv.iloc[i, j]:.2f}' + ('' if piv.columns[j] in ('M1_control',) or np.isnan(d) else f'\n({d:+.2f})'),
                    ha='center', va='center', color='w' if piv.iloc[i, j] < .8 else 'k', fontsize=8)
    fig.colorbar(im, label='mean AUC')
    ax.set_title('Toy tasks: AUC (mean over draws, N=40/80, seeds); in brackets: delta vs. M1 control')
    fig.tight_layout()
    fig.savefig(RESULTS / 'fig_toy_heatmap.png', dpi=150)
    plt.close(fig)
    piv.round(3).to_csv(RESULTS / 'toy_table.csv')


def sweep_curves():
    df = pd.read_csv(RESULTS / 'sweep.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4), sharey=True)
    for ax, mech in zip(axes, ['mcar', 'mnar', 'mnar_mid']):
        d = df[df.mech == mech]
        for m in ALL_ORDER:
            s = d[d.model == m]
            if s.empty:
                continue
            per = s.groupby(['rate', 'task', 'split', 'seed']).auc.mean().reset_index()   # per model-seed run
            by_rate = per.groupby('rate').auc.agg(['mean', 'sem'])
            ax.errorbar(by_rate.index * 100, by_rate['mean'], yerr=by_rate['sem'], label=LABEL[m], color=COL[m],
                        lw=2.2 if m in ('M1_control', 'M4_missing') else 1.2,
                        ls='--' if m.startswith('ref') else '-', marker='o', ms=3, capsize=2)
        ax.set_title({'mcar': 'Cells missing completely at random', 'mnar': 'Larger values more likely missing\n(same family as M4 training)',
                     'mnar_mid': 'Middle values more likely missing\n(NOT in any training prior)'}[mech])
        ax.set_xlabel('% of cells missing (train and test)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('AUC (6 complete OpenML datasets)')
    axes[2].legend(fontsize=7.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(RESULTS / 'fig_missing_sweep.png', dpi=150)
    plt.close(fig)


def real_table():
    df = pd.read_csv(RESULTS / 'real.csv')
    per = df.groupby(['task', 'has_nan', 'model', 'seed']).auc.mean().reset_index()
    t = per.groupby(['task', 'has_nan', 'model']).auc.agg(['mean', 'std']).reset_index()
    order = [m for m in ALL_ORDER if m in t.model.unique()]
    lines = ['| dataset | NaN | ' + ' | '.join(LABEL[m] for m in order) + ' |', '|---|---|' + '---|' * len(order)]
    for (task, has_nan), g in t.groupby(['task', 'has_nan'], sort=False):
        best = g['mean'].max()
        cells = []
        for m in order:
            r = g[g.model == m]
            v = '' if r.empty else f"{r['mean'].iloc[0]:.3f}" + (f" ±{r['std'].iloc[0]:.3f}" if r['std'].iloc[0] == r['std'].iloc[0] else '')
            cells.append(f'**{v}**' if (not r.empty and r['mean'].iloc[0] == best) else v)
        lines.append(f"| {task} | {'yes' if has_nan else ''} | " + ' | '.join(cells) + ' |')
    for flag, name in [(False, 'mean, complete datasets'), (True, 'mean, datasets with natural NaN')]:
        g = t[t.has_nan == flag].groupby('model')['mean'].mean()
        lines.append(f'| **{name}** | | ' + ' | '.join(f'{g.get(m, np.nan):.3f}' for m in order) + ' |')
    (RESULTS / 'real_table.md').write_text('\n'.join(lines) + '\n')


def train_table():
    rows = [json.loads(p.read_text()) for p in sorted((RESULTS / 'train').glob('*.json'))]
    if not rows:
        return
    df = pd.DataFrame(rows).drop(columns='curve')
    g = df.groupby('model').agg(runs=('seed', 'count'), minutes=('wall_seconds', lambda s: s.mean() / 60),
                                bc_auc=('breast_cancer_auc', 'mean'))
    g.round(2).to_csv(RESULTS / 'train_summary.csv')
    fig, ax = plt.subplots(figsize=(6, 4))
    for p in sorted((RESULTS / 'train').glob('*.json')):
        r = json.loads(p.read_text())
        ax.plot([t / 60 for t, _ in r['curve']], [a for _, a in r['curve']], color=COL[r['model']], alpha=.7,
                label=LABEL[r['model']])
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=7)
    ax.set_xlabel('training minutes (wall-clock, laptop)'); ax.set_ylabel('breast-cancer AUC (sanity check)')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(RESULTS / 'fig_training.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    train_table()
    for fn, needs in [(decision_maps, None), (toy_heatmap, 'toy.csv'), (sweep_curves, 'sweep.csv'), (real_table, 'real.csv')]:
        if needs is None or (RESULTS / needs).exists():
            fn()
            print('done', fn.__name__)
