"""Restyle existing amplitude-floor curves and SEM, preserving full/zoom ranges."""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import os
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='FigureS15_mpl_'))
HERE = REPO_ROOT / 'data/figures/supp16'
sys.path.insert(0, str(REPO_ROOT / 'data/figures/supp16/code'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pre_plot_tools_v01 import style, add_panel, curve, legend, finish, COLORS
METRICS = [('exact_recall', 'Exact recall', (0, 0.72), (0.05, 0.45), [0, 0.2, 0.4, 0.6], [0.1, 0.2, 0.3, 0.4]), ('exact_precision', 'Exact precision', (0, 0.5), (0.07, 0.35), [0, 0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3]), ('block_f1', 'Block-level F1', (0.35, 1.02), (0.74, 1.01), [0.4, 0.6, 0.8, 1.0], [0.75, 0.85, 0.95]), ('test_error', 'Relative test error', (0.38, 1.02), (0.4, 0.62), [0.4, 0.6, 0.8, 1.0], [0.4, 0.5, 0.6])]
FLOORS = [('BC_floor_0.0001', 'BC, $w_{\\rm floor}=10^{-4}$', '#0b7285'), ('BC_floor_0.001', 'BC, $w_{\\rm floor}=10^{-3}$', '#74c0bc'), ('BC_floor_0.01', 'BC, $w_{\\rm floor}=0.01$', '#1f77b4'), ('BC_floor_0.03', 'BC, $w_{\\rm floor}=0.03$', '#e76f51'), ('BC_floor_0.1', 'BC, $w_{\\rm floor}=0.1$', '#8d99ae')]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', type=int, default=2)
    args = parser.parse_args()
    source = REPO_ROOT / 'data/figures/supp16/FigureS15_display_values_v01.csv'
    provenance = source.with_name('FigureS15_vector_recovery_v01.json')
    data = pd.read_csv(source)
    assert len(data) == 540
    style()
    fig = plt.figure(figsize=(7.0, 8.2), dpi=150)
    panels = []
    curves = []
    handles = {}
    methods = [(m, m, COLORS[m]) for m in ['VG', 'LASSO', 'MCP', 'SCAD']] + FLOORS
    for row, (metric, title, full, zoom, fticks, zticks) in enumerate(METRICS):
        bottom = 5.7 - row * 1.6
        fig.text(0.62 / 7, (bottom + 1.24) / 8.2, f'({chr(97 + row)})', fontsize=11, fontweight='bold', ha='left', va='center')
        fig.text(0.97 / 7, (bottom + 1.24) / 8.2, title, fontsize=10, ha='left', va='center')
        for col in range(2):
            pi = row * 2 + col
            box = (0.62 + col * 3.3, bottom, 2.84, 1.15)
            xlim = (0.5, 15.5) if col == 0 else (2.8, 6.2)
            ylim = full if col == 0 else zoom
            ax = add_panel(fig, box, xlim, ylim, [1, 4, 7, 10, 15] if col == 0 else [3, 4, 5, 6], fticks if col == 0 else zticks)
            ax.axvline(4, color='#888888', linestyle=':', linewidth=0.55)
            for method, label, color in methods:
                sub = data[(data.metric == metric) & (data.method == method)].sort_values('K')
                handles[method] = curve(ax, sub.K, sub['mean'], sub['sem'], label, color, curves, pi, f'{metric}_{col}_{method}')
            if row == 3:
                ax.set_xlabel('Realized selected feature count $K$', labelpad=4)
            panels.append(dict(panel=pi, metric=metric, view='full' if col == 0 else 'zoom', box_inches=box, xlim=xlim, ylim=ylim))
    fig.text(2.04 / 7, 7.16 / 8.2, 'Full range', ha='center', va='center', fontsize=10)
    fig.text(5.34 / 7, 7.16 / 8.2, 'Zoom near $K=4$', ha='center', va='center', fontsize=10)
    legend(fig, [handles[m] for m in ['VG', 'LASSO', 'SCAD', 'MCP']], ['VG', 'LASSO', 'SCAD', 'MCP'], 4, (0.52, 0.992))
    legend(fig, [handles[m] for m, _, _ in FLOORS], [label for _, label, _ in FLOORS], 3, (0.52, 0.952))
    caption = '% Designed at 7.0 x 8.2 inches. Use figure* in a two-column manuscript.\n% Insert at this width without a height cap.\n\\begin{figure}[t]\n\\centering\n\\includegraphics[width=7.0in]{FigureS15.pdf}\n\\caption{Sensitivity of BC to the positive-amplitude floor on A2 at $M_{\\mathrm{tr}}=40$. The tested values are $w_{\\mathrm{floor}}\\in\\{10^{-4},10^{-3},10^{-2},3\\times10^{-2},10^{-1}\\}$. Rows show (a) exact recall, (b) exact precision, (c) block-level F1, and (d) held-out test error. The left column shows the full ranges and the right column shows the corresponding zoomed views. Curves summarize 100 repeated splits, 20 initialization seeds, and both continuation directions. Error bars show one standard error of the mean where available in the archived figure. VG, LASSO, MCP, and SCAD are fixed reference curves. The dotted vertical line marks $K=4$.}\n\\label{fig:supp_wfloor_sensitivity}\n\\end{figure}\n'
    finish(fig, HERE, 15, args.version, __file__, [source, provenance], panels, curves, caption, dict(uncertainty='SEM where encoded in the source. The archived VG reference has no SEM bars.', data_scope='Finite-precision means and SEM recovered from archived vector PDF, not raw experiments.', original_selection_reexecuted=False, full_and_zoom_ranges_preserved=True, color_note='BC floor 0.01 uses standard BC blue. The four other floor settings retain their archived colors.'))
if __name__ == '__main__':
    main()
