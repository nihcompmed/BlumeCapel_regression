"""Correct the Figure S10 ablation legend without rerunning model selection.

Run from any working directory. Existing version directories are never replaced.
"""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='FigureS09_mpl_'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text
HERE = REPO_ROOT / 'data/figures/supp10'
INPUT = REPO_ROOT / 'data/figures/supp10'
SOURCE = REPO_ROOT / 'data/figures/supp10/validation_selected_coeff_spectrum_top80.csv'
SUMMARY = REPO_ROOT / 'data/figures/supp10/validation_selected_coeff_spectrum_summary.csv'
METHODS = [('bc_full', 'BC', '#1f77b4'), ('bc_no_sign_entropy', 'BC no sign entropy', '#E69F00'), ('bc_vg_variance', 'BC no sign entropy + VG variance', '#009E73'), ('vg', 'VG', '#c77dff')]
DATASETS = [('A1b', 'A1'), ('A2', 'A2')]
SIZE = (7.0, 3.65)
BOXES = [(0.62, 0.55, 2.84, 2.4), (3.91, 0.55, 2.84, 2.4)]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'FigureS10_ablation_label_corrected_v{args.version:02d}'
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 10, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'path.simplify': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    raw = pd.read_csv(SOURCE)
    chosen = raw[(raw.M == 30) & raw['rank'].between(1, 40)].copy()
    assert len(chosen) == 6400
    assert not chosen.duplicated(['dataset', 'method', 'repeat', 'rank']).any()
    assert np.isfinite(chosen.cum_l1_frac).all()
    assert chosen.cum_l1_frac.between(0, 1).all()
    rows = []
    for (dataset, method, rank), group in chosen.groupby(['dataset', 'method', 'rank']):
        values = group.cum_l1_frac.to_numpy(dtype=float)
        assert len(values) == 20 and group['repeat'].nunique() == 20
        mean = values.mean()
        sem = values.std(ddof=1) / math.sqrt(len(values))
        rows.append(dict(dataset=dataset, method=method, rank=int(rank), n=20, mean=float(mean), sem=float(sem), lower=float(max(mean - sem, 0)), upper=float(min(mean + sem, 1))))
    table = pd.DataFrame(rows).sort_values(['dataset', 'method', 'rank'])
    table.to_csv(out / 'plotted_mean_sem_v01.csv', index=False)
    fig = plt.figure(figsize=SIZE, dpi=150)
    axes = []
    arrays = {}
    curves = []
    for panel, ((dataset, label), box) in enumerate(zip(DATASETS, BOXES)):
        ax = fig.add_axes(np.array(box) / np.array([SIZE[0], SIZE[1], SIZE[0], SIZE[1]]))
        axes.append(ax)
        for method, method_label, color in METHODS:
            group = table[(table.dataset == dataset) & (table.method == method)].sort_values('rank')
            assert np.array_equal(group['rank'], np.arange(1, 41))
            x, mean, lower, upper = [group[c].to_numpy(dtype=float) for c in ['rank', 'mean', 'lower', 'upper']]
            band = ax.fill_between(x, lower, upper, color=color, alpha=0.12, linewidth=0, zorder=2)
            line, = ax.plot(x, mean, color=color, linewidth=0.75, linestyle='-', marker=None, label=method_label, zorder=3)
            key = f'{dataset}_{method}'
            for col in ['rank', 'mean', 'sem', 'lower', 'upper']:
                arrays[f'{key}_{col}'] = group[col].to_numpy(dtype=float)
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), mean)
            curves.append(dict(panel=panel, key=key, dataset=dataset, method=method, label=method_label, color=color, linewidth_pt=0.75, linestyle='solid', marker='None', samples=40, uncertainty='mean +/- sample standard deviation / sqrt(20)', band_clip=[0, 1], band_alpha=0.12))
        ax.axvline(4, color='#555555', linestyle=':', linewidth=0.55, zorder=1)
        ax.set(xlim=(1, 40), ylim=(0, 1.02), xticks=[1, 4, 10, 20, 30, 40], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1], xlabel='Coefficient rank $r$')
        ax.grid(True, linewidth=0.35, color='#d7d7d7', alpha=0.7)
        ax.set_axisbelow(True)
        if panel == 0:
            ax.set_ylabel('Cumulative $L_1$ mass, $C(r)$', labelpad=5)
        else:
            ax.tick_params(labelleft=False)
        ax.text(0, 1.045, f'({chr(97 + panel)})', transform=ax.transAxes, fontsize=11, fontweight='bold', ha='left', va='bottom')
        ax.text(0.5, 1.045, label, transform=ax.transAxes, fontsize=11, fontweight='bold', ha='center', va='bottom')
        ax.get_xticklabels()[-1].set_ha('right')
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=4, frameon=False, handlelength=1.8, columnspacing=1.15, handletextpad=0.55, borderaxespad=0.3)
    for handle in legend.legend_handles:
        handle.set_linewidth(0.9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_records = []
    bboxes = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bb = text.get_window_extent(renderer)
        assert bb.x0 >= 0 and bb.y0 >= 0 and (bb.x1 <= fig.bbox.width) and (bb.y1 <= fig.bbox.height), text.get_text()
        text_records.append(dict(text=text.get_text(), fontsize_pt=text.get_fontsize(), fontweight=text.get_fontweight(), rotation=text.get_rotation(), bbox_pixels=list(bb.extents)))
        bboxes.append((text.get_text(), bb))
    overlaps = []
    for i, (name, bb) in enumerate(bboxes):
        for other, ob in bboxes[i + 1:]:
            if min(bb.x1, ob.x1) - max(bb.x0, ob.x0) > 1 and min(bb.y1, ob.y1) - max(bb.y0, ob.y0) > 1:
                overlaps.append([name, other])
    assert not overlaps, overlaps
    np.savez_compressed(out / 'plotted_values_v01.npz', **arrays)
    fig.savefig(out / f'{stem}.png', dpi=600, facecolor='white', transparent=False)
    fig.savefig(out / f'{stem}.pdf', facecolor='white', transparent=False)
    plt.close(fig)
    caption = '% Designed at 7.0 x 3.65 inches. Use figure* in a two-column manuscript.\n% Insert at this width without a height cap or other scaling.\n\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\textwidth,height=0.72\\textheight,keepaspectratio]{figuresupp/FigureS10_ablation_label_corrected_v01.pdf}\n\\caption{Cumulative coefficient mass for (a) A1 and (b) A2 at $M_{\\mathrm{tr}}=30$. Curves show the mean $C(r)=\\sum_{j\\leq r}|\\hat\\alpha|_{(j)}/\\sum_i|\\hat\\alpha_i|$ over 20 repeats for validation-selected candidates from full BC, BC without conditional sign entropy, BC without conditional sign entropy and with the VG coefficient variance, and VG. Absolute effective coefficients are ordered from largest to smallest within each repeat. Shaded bands show one standard error of the mean and are bounded by zero and one. The dotted vertical line marks $r=4$.}\n\\label{fig:supp_a1a2_cumulative_coeff_mass_Mtr30}\n\\end{figure}\n'
    (out / 'FigureS10_include_ablation_label_corrected_v01.tex').write_text(caption)
    report = dict(command=[sys.executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), canvas_inches=SIZE, png_dpi=600, inputs=[dict(path=str(p), sha256=sha(p)) for p in [SOURCE, SUMMARY]], source_plotting_code=dict(path=str(REPO_ROOT / 'figures/_helpers/soft_hard_concentration.py'), sha256=sha(REPO_ROOT / 'figures/_helpers/soft_hard_concentration.py')), environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__, matplotlib=mpl.__version__), selection=dict(M=30, rank_range=[1, 40], repeats_per_method=20, source_tag='validation_selected', new_model_selection=False, new_random_sampling=False), curves=curves, axes=[dict(panel=i, box_inches=box, xlim=[1, 40], ylim=[0, 1.02]) for i, box in enumerate(BOXES)], fonts_pt=dict(ticks=9, axes=9.5, legend=10, panels=11, groups=11, annotations=9), text_records=text_records, text_overlaps=overlaps, clipped_text_count=0, arrays_sha256=sha(out / 'plotted_values_v01.npz'), outputs={ext: sha(out / f'{stem}.{ext}') for ext in ['pdf', 'png']}, interpretation='Archived per-repeat cumulative L1 fractions, aggregated exactly as in the original plotting function. Bands are SEM, not confidence intervals. No new optimization or upstream selection audit.')
    (out / 'plot_provenance_v01.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(output_directory=str(out), curves=len(curves), samples=320, raw_repeat_rank_values=len(chosen), text_overlap_count=len(overlaps)), indent=2))
if __name__ == '__main__':
    main()
