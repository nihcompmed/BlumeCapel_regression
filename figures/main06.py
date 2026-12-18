"""Format archived Figure 07 at final size, retaining method markers and SEM.

Inputs contain vector-PDF display coordinates, not the missing raw tables.
Run with Anaconda Python. Choose a fresh --output directory on every run.
"""
from blumecapel.paths import ROOT as REPO_ROOT
import os
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='figure07_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main06'
INPUT = REPO_ROOT / 'data/figures/main06/Figure07_display_values_v01.csv'
GEOMETRY = REPO_ROOT / 'data/figures/main06/Figure07_vector_coordinates_v01.json'
COLORS = {'BC': '#1f77b4', 'VG': '#9467bd', 'LASSO': '#ff7f0e', 'MCP': '#2ca02c', 'SCAD': '#d62728'}
MARKERS = {'BC': 'o', 'VG': 's', 'LASSO': '^', 'MCP': 'D', 'SCAD': 'v'}
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'headings': 10.0, 'legend': 10.0, 'dataset': 11.0, 'annotations': 9.0}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def build(data, geometry):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'axes.titleweight': 'normal', 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 10, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.bbox': None})
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 5.2), dpi=150)
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.115, top=0.875, wspace=0.19, hspace=0.42)
    plotted = []
    for row, dataset in enumerate(('Gasoline', 'Riboflavin')):
        for col, m in enumerate((10, 20, 30, 35)):
            ax = axes[row, col]
            if dataset == 'Riboflavin' and m == 10:
                ax.set_axis_off()
                continue
            group = data[(data.dataset == dataset) & (data.M == m)]
            ax.set_gid(f'{dataset}_{m}')
            ax.set_xlim(1, 15)
            ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
            ax.set_ylim(*((0.1, 0.9) if row == 0 else (0.66, 1.05)))
            ax.set_yticks(np.arange(0.1, 0.91, 0.1) if row == 0 else [0.7, 0.8, 0.9, 1.0])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.grid(True, alpha=0.24, linewidth=0.33)
            ax.set_title(f'$M_{{\\mathrm{{tr}}}}={m}$', pad=6, fontsize=10, fontweight='normal')
            for method, color in COLORS.items():
                d = group[group.method == method].sort_values('K')
                x = d.K.to_numpy()
                y = d['mean'].to_numpy()
                line, = ax.plot(x, y, color=color, marker=MARKERS[method], markersize=2, markeredgewidth=0.45, linewidth=0.75, linestyle='-', zorder=3)
                band = ax.fill_between(x, d.lower_sem, d.upper_sem, color=color, alpha=0.1, linewidth=0, zorder=2)
                np.testing.assert_array_equal(line.get_ydata(), y)
                vertices = band.get_paths()[0].vertices
                for k, low, high in zip(x, d.lower_sem, d.upper_sem):
                    yy = vertices[vertices[:, 0] == k, 1]
                    np.testing.assert_array_equal([yy.min(), yy.max()], [low, high])
                plotted.append(dict(dataset=dataset, M=m, method=method, K=x.tolist(), mean=y.tolist(), lower_sem=d.lower_sem.tolist(), upper_sem=d.upper_sem.tolist()))
            if row == 0 and col == 0 or (row == 1 and col == 1):
                ax.set_ylabel('Mean held-out normalized RMSE', fontsize=9.5, labelpad=5)
            else:
                ax.tick_params(axis='y', labelleft=False)
            if row == 0:
                ax.tick_params(axis='x', labelbottom=False)
            if row == 0 and m != 10:
                inset = ax.inset_axes([0.43, 0.5, 0.52, 0.43])
                inset.set_gid(f'Gasoline_{m}_inset')
                limits = next((c['ylim'] for c in geometry['checks']['inset_checks'] if c['M'] == m))
                inset.set_xlim(2, 8)
                inset.set_ylim(*limits)
                inset.set_xticks([2, 4, 6, 8])
                inset.set_yticks([0.2, 0.4] if m == 20 else [0.1, 0.15, 0.2, 0.25])
                inset.yaxis.set_major_formatter(FormatStrFormatter('%.1f' if m == 20 else '%.2f'))
                inset.grid(True, alpha=0.22, linewidth=0.25)
                for method, color in COLORS.items():
                    d = group[(group.method == method) & group.K.between(2, 8)]
                    inset.plot(d.K, d['mean'], color=color, marker=MARKERS[method], markersize=1.3, markeredgewidth=0.3, linewidth=0.75, zorder=3)
                inset.tick_params(labelsize=9, pad=2, length=2, width=0.5)
                for spine in inset.spines.values():
                    spine.set_alpha(0.9)
    handles = [Line2D([0], [0], color=c, marker=MARKERS[m], markersize=2.5, markeredgewidth=0.45, linewidth=0.9, label=m) for m, c in COLORS.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.55, 0.989), ncol=5, frameon=False, handlelength=1.6, handletextpad=0.55, columnspacing=1.05, prop={'family': 'DejaVu Sans', 'size': 10, 'weight': 'normal'})
    for row, dataset in enumerate(('Gasoline', 'Riboflavin')):
        box = axes[row, 0].get_position()
        fig.text(0.016, (box.y0 + box.y1) / 2, dataset, rotation=90, ha='left', va='center', fontsize=11, fontweight='bold')
    fig.supxlabel('Selected feature count $K$', fontsize=9.5, y=0.035)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and (box.x1 <= fig.bbox.width) and (box.y1 <= fig.bbox.height), (artist.get_text(), box)
        texts.append(dict(text=artist.get_text(), fontsize=artist.get_fontsize(), weight=artist.get_fontweight(), box_px=list(box.bounds)))
    return (fig, plotted, texts)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    data = pd.read_csv(INPUT, float_precision='round_trip')
    geometry = json.loads(GEOMETRY.read_text())
    assert len(data) == 525
    a.output.mkdir(parents=True, exist_ok=False)
    fig, plotted, texts = build(data, geometry)
    base = a.output / 'Figure06_shaded_no_annotation_v02'
    fig.savefig(base.with_suffix('.pdf'), facecolor='white', bbox_inches=None)
    fig.savefig(base.with_suffix('.png'), dpi=600, facecolor='white', bbox_inches=None)
    fig.savefig(a.output / 'preview_v01.png', dpi=180, facecolor='white', bbox_inches=None)
    provenance = dict(scope='Remove only the not-evaluated annotation from the shaded figure. No fitting, selection, or new statistical results.', retained='2x4 arrangement, absent Riboflavin M=10 panel, all means, SEM envelopes, method markers, colors, limits and inset ranges', source=str(INPUT), source_sha256=sha(INPUT), geometry_sha256=sha(GEOMETRY), script=str(Path(__file__).resolve()), script_sha256=sha(__file__), command=[sys.executable, *sys.argv], python=platform.python_version(), matplotlib=matplotlib.__version__, numpy=np.__version__, pandas=pd.__version__, figure_inches=[7.0, 5.2], png_dpi=600, pdf_fonttype=42, fonts=FONTS, curves=plotted, text_audit=texts, outputs={str(base.with_suffix(s)): sha(base.with_suffix(s)) for s in ('.pdf', '.png')})
    with (a.output / 'plot_provenance_v01.json').open('x') as f:
        json.dump(provenance, f, indent=2)
        f.write('\n')
    plt.close(fig)
    print(json.dumps({'pdf': str(base.with_suffix('.pdf')), 'png': str(base.with_suffix('.png')), 'canvas_inches': [7, 5.2], 'verified_curves': len(plotted)}))
if __name__ == '__main__':
    main()
