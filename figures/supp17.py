"""Compute the archived seed-budget statistic and reflow its fifteen panels."""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='FigureS16_mpl_'))
HERE = REPO_ROOT / 'data/figures/supp17'
sys.path.insert(0, str(REPO_ROOT / 'data/figures/supp17/code'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from pre_plot_tools_v01 import style, add_panel, curve, legend, finish, COLORS, sha
DATASETS = [('ames', 'Ames Housing'), ('concrete_cleanphys53', 'Concrete'), ('bike_fullX_hourK1prod_poly2', 'Bike Sharing')]
BUDGETS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    manifest = json.loads((REPO_ROOT / 'data/figures/supp17/manifest_v01.json').read_text())
    expected = {r['sha256'] for r in manifest['inputs'] if r.get('status') == 'copied'}
    inputs = sorted((REPO_ROOT / 'data/figures/supp17').rglob('*seedbudget_summary_K1to25.csv'))
    assert len(inputs) == 30
    rows = []
    for path in inputs:
        assert sha(path) in expected
        d = pd.read_csv(path)
        d = d[d.seed_budget.isin(BUDGETS) & d.targetK.between(1, 15) & np.isfinite(d.test_mean)]
        assert not d.duplicated(['seed_budget', 'targetK']).any()
        ref = d[d.seed_budget == 100].set_index('targetK').test_mean
        for budget in BUDGETS:
            current = d[d.seed_budget == budget].set_index('targetK').test_mean
            ks = current.index.intersection(ref.index).sort_values()
            values = abs(current.loc[ks].to_numpy() - ref.loc[ks].to_numpy())
            rows.append(dict(dataset=d.dataset.iloc[0], M=int(d.M.iloc[0]), method=d.method.iloc[0], seed_budget=budget, Delta_abs=float(values.mean()), n_K_used=len(ks), common_K=ks.tolist()))
    table = pd.DataFrame(rows)
    assert len(table) == 330
    style()
    fig = plt.figure(figsize=(7.0, 7.8), dpi=150)
    panels = []
    curves = []
    handles = {}
    for row, M in enumerate([10, 20, 30, 40, 50]):
        for col, (dataset, label) in enumerate(DATASETS):
            pi = row * 3 + col
            box = (0.62 + col * 2.18, 6.0 - row * 1.35, 1.75, 1.08)
            sub = table[(table.dataset == dataset) & (table.M == M)]
            ylim = (0, float(sub.Delta_abs.max()) * 1.08)
            ax = add_panel(fig, box, (0.25, 104.75), ylim, [5, 20, 50, 100])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune='upper'))
            for method in ['BC', 'VG']:
                group = sub[sub.method == method].sort_values('seed_budget')
                handles[method] = curve(ax, group.seed_budget, group.Delta_abs, None, method, COLORS[method], curves, pi, f'{dataset}_{M}_{method}')
            ax.text(0.97, 0.91, f'$M_{{\\mathrm{{tr}}}}={M}$', transform=ax.transAxes, ha='right', va='top', fontsize=10)
            if col == 0:
                ax.set_ylabel('$\\Delta_B$', labelpad=4)
            if row < 4:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('Seed budget $B$', labelpad=4)
            if row == 0:
                fig.text((box[0] + box[2] / 2) / 7, 7.3 / 7.8, f'({chr(97 + col)}) {label}', ha='center', va='center', fontsize=11, fontweight='bold')
            panels.append(dict(panel=pi, dataset=dataset, M=M, box_inches=box, xlim=[0.25, 104.75], ylim=ylim))
    legend(fig, [handles['BC'], handles['VG']], ['BC', 'VG'], 2, (0.52, 0.99))
    caption = '% Designed at 7.0 x 7.8 inches. Use figure* in a two-column manuscript.\n% Insert at this width without a height cap.\n\\begin{figure}[t]\n\\centering\n\\includegraphics[width=7.0in]{FigureS16.pdf}\n\\caption{Seed-budget stability for BC and VG. Columns show (a) Ames Housing, (b) Concrete, and (c) Bike Sharing. Rows show $M_{\\mathrm{tr}}=10,20,30,40,50$ from top to bottom. Each curve gives the mean absolute deviation $\\Delta_B$ between the budget-$B$ and 100-seed error-versus-target-$K$ curves over their common target counts in $K=1,\\ldots,15$. Each method is compared with its own 100-seed reference. Budget $B$ includes initialization labels $0,\\ldots,B-1$ and both continuation directions. The archived diagnostic prefers exact realized $K$ and uses the nearest realized count when exact coverage is absent.}\n\\label{fig:supp_seed_budget_detailed}\n\\end{figure}\n'
    out = finish(fig, HERE, 16, args.version, __file__, inputs, panels, curves, caption, dict(uncertainty='None. Delta_B is a deterministic mean absolute deviation across common target K values.', budget_values=BUDGETS, K_range=[1, 15], computed_statistic=rows, data_scope='Recomputed from the thirty archived seed-budget summary tables. Original selection and optimization were not rerun.'))
    table.drop(columns='common_K').to_csv(out / 'seed_budget_delta_v01.csv', index=False)
if __name__ == '__main__':
    main()
