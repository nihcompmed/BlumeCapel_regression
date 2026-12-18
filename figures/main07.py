"""Redraw the archived Figure 08 display values with PRE fonts and shaded SEM bands."""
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='figure08_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.text import Text
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main07'
INPUT = REPO_ROOT / 'data/figures/main07/Figure08_display_values_v01.csv'
GEOMETRY = REPO_ROOT / 'data/figures/main07/Figure08_vector_coordinates_v01.json'
COLORS = {'BC': '#1f77b4', 'VG': '#9467bd', 'LASSO': '#ff7f0e', 'MCP': '#2ca02c', 'SCAD': '#d62728'}
MARKERS = {'BC': 'o', 'VG': 's', 'LASSO': '^', 'MCP': 'D', 'SCAD': 'v'}
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'headings': 10.0, 'legend': 10.0, 'dataset': 11.0, 'annotations': 9.0}
SIZE = (7.0, 5.6)
TRAINING_SIZES = (10, 30, 50)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def shaded_curve(ax, d, method):
    x = d.K.to_numpy()
    y = d['mean'].to_numpy()
    low = d.lower_sem.to_numpy()
    high = d.upper_sem.to_numpy()
    line, = ax.plot(x, y, color=COLORS[method], marker=MARKERS[method], markersize=3.0, markeredgewidth=0.45, linestyle='-', linewidth=0.75, zorder=3)
    band = ax.fill_between(x, low, high, color=COLORS[method], alpha=0.1, linewidth=0, zorder=2)
    np.testing.assert_array_equal(line.get_xdata(), x)
    np.testing.assert_array_equal(line.get_ydata(), y)
    vertices = band.get_paths()[0].vertices
    for k, l, h in zip(x, low, high):
        yy = vertices[vertices[:, 0] == k, 1]
        np.testing.assert_array_equal([yy.min(), yy.max()], [l, h])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(INPUT, float_precision='round_trip')
    geometry = json.loads(GEOMETRY.read_text())
    assert len(data) == 1122
    protected = []
    protected_hashes = {str(p): sha(p) for p in protected}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'axes.titleweight': 'normal', 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 10, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': None, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(3, 3, figsize=SIZE, dpi=150)
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.484 / SIZE[1], top=1 - 0.704 / SIZE[1], wspace=0.3, hspace=0.34)
    plotted = []
    axes_info = []
    for i, dataset in enumerate(('Ames Housing', 'Concrete', 'Bike Sharing')):
        for j, m in enumerate(TRAINING_SIZES):
            ax = axes[j, i]
            group = data[(data.dataset == dataset) & (data.M == m)]
            panel = next((p for p in geometry['panels'] if p['dataset'] == dataset and p['M'] == m))
            ax.set_xlim(1, 15)
            ax.set_ylim(*panel['ylim'])
            ax.set_xticks([1, 5, 10, 15])
            ax.set_yticks(panel['ticks'], panel['tick_labels'])
            ax.grid(True, alpha=0.24, linewidth=0.33)
            if j < len(TRAINING_SIZES) - 1:
                ax.tick_params(axis='x', labelbottom=False)
            if j == 0:
                ax.set_title(dataset, pad=7, fontsize=11, fontweight='bold')
            for method in COLORS:
                d = group[group.method == method].sort_values('K')
                shaded_curve(ax, d, method)
                plotted.append(dict(dataset=dataset, M=m, method=method, K=d.K.tolist(), mean=d['mean'].tolist(), lower_sem=d.lower_sem.tolist(), upper_sem=d.upper_sem.tolist()))
            axes_info.append(dict(dataset=dataset, M=m, kind='main', position=list(ax.get_position().bounds), xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim())))
            inset_info = next((p for p in geometry['insets'] if p['dataset'] == dataset and p['M'] == m), None)
            if inset_info:
                special = dataset == 'Concrete' and m == 10
                rect = [0.21, 0.58, 0.39, 0.37] if special else [0.43, 0.6, 0.41, 0.36]
                ylim = list(inset_info['ylim'])
                yticks = list(inset_info['ticks'])
                ylabels = list(inset_info['tick_labels'])
                if dataset == 'Concrete' and m == 30:
                    ylim = [0.52, 0.6]
                    yticks = [0.52, 0.56, 0.6]
                    ylabels = ['0.52', '0.56', '0.60']
                if dataset == 'Concrete' and m == 50:
                    rect = [0.43, 0.42, 0.41, 0.54]
                    ylim = [inset_info['ylim'][0], 0.53]
                    yticks = [0.5, 0.51, 0.52, 0.53]
                    ylabels = ['0.50', '0.51', '0.52', '0.53']
                iax = ax.inset_axes(rect)
                iax.set_xlim(*inset_info['xlim'])
                iax.set_ylim(*ylim)
                iax.set_xticks([1, 4, 8] if special else [3, 6, 10])
                iax.set_yticks(yticks, ylabels)
                iax.grid(True, alpha=0.2, linewidth=0.25)
                for method in COLORS:
                    d = group[(group.method == method) & group.K.between(*inset_info['xlim'])].sort_values('K')
                    shaded_curve(iax, d, method)
                axes_info.append(dict(dataset=dataset, M=m, kind='inset', position=list(iax.get_position().bounds), xlim=list(iax.get_xlim()), ylim=list(iax.get_ylim())))
    handles = [Line2D([0], [0], color=c, marker=MARKERS[m], markersize=3.0, markeredgewidth=0.45, linewidth=0.9, label=m) for m, c in COLORS.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.55, 0.995), ncol=5, frameon=False, handlelength=1.6, handletextpad=0.55, columnspacing=1.05, prop={'family': 'DejaVu Sans', 'size': 10, 'weight': 'normal'})
    for j, m in enumerate(TRAINING_SIZES):
        box = axes[j, 0].get_position()
        fig.text(0.072, (box.y0 + box.y1) / 2, f'$M_{{\\mathrm{{tr}}}}={m}$', rotation=90, ha='center', va='center', fontsize=10, fontweight='normal')
    fig.text(0.016, 0.51, 'Mean held-out normalized RMSE', rotation=90, ha='center', va='center', fontsize=9.5)
    fig.supxlabel('Selected feature count $K$', fontsize=9.5, y=0.1408 / SIZE[1])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and (box.x1 <= fig.bbox.width) and (box.y1 <= fig.bbox.height), (artist.get_text(), box)
        texts.append(dict(text=artist.get_text(), fontsize=artist.get_fontsize(), weight=artist.get_fontweight(), box_px=list(box.bounds)))
    marker_geometry = {}
    for method, shape in MARKERS.items():
        marker = MarkerStyle(shape)
        box = marker.get_path().transformed(marker.get_transform()).get_extents()
        mm = [box.width * 3 * 25.4 / 72, box.height * 3 * 25.4 / 72]
        assert min(mm) >= 1.0
        marker_geometry[method] = dict(size_pt=3.0, width_height_mm=mm)
    args.output.mkdir(parents=True, exist_ok=False)
    base = args.output / 'Figure07_shaded_Concrete_M50_ymax053_v04'
    fig.savefig(base.with_suffix('.pdf'), facecolor='white', bbox_inches=None)
    fig.savefig(base.with_suffix('.png'), dpi=600, facecolor='white', bbox_inches=None)
    fig.savefig(args.output / 'preview_v01.png', dpi=180, facecolor='white', bbox_inches=None)
    provenance = dict(scope='Final requested Concrete inset zoom. Mtr30 ymin=0.52. Mtr50 ymax=0.53 and inset height multiplied by 1.5. No experimental rerun.', layout='Three rows for training sizes 10,30,50; three columns for Ames Housing, Concrete, Bike Sharing.', displayed_training_sizes=TRAINING_SIZES, full_training_sizes=(10, 20, 30, 40, 50), inset_changes={'Concrete_M30': {'ylim': [0.52, 0.6]}, 'Concrete_M50': {'ylim': [0.49, 0.53], 'relative_box': [0.43, 0.42, 0.41, 0.54], 'height_factor': 1.5}}, full_comparison=str(REPO_ROOT / 'data/figures/main07/Figure07_shaded_v01.pdf'), uncertainty='Shaded mean plus/minus one SEM bands with alpha 0.10; endpoints preserved. Insets also show bands.', input=str(INPUT), input_sha256=sha(INPUT), geometry_sha256=sha(GEOMETRY), script=str(Path(__file__).resolve()), script_sha256=sha(__file__), command=[sys.executable, *sys.argv], python=platform.python_version(), matplotlib=matplotlib.__version__, numpy=np.__version__, pandas=pd.__version__, figure_inches=SIZE, png_dpi=600, pdf_fonttype=42, fonts=FONTS, marker_geometry=marker_geometry, band_style=dict(alpha=0.1, linewidth_pt=0), missing_K=[r for r in geometry['checks']['missing_K'] if r['M'] in TRAINING_SIZES], curves=plotted, axes=axes_info, text_audit=texts, protected_files=protected_hashes, outputs={str(base.with_suffix(ext)): sha(base.with_suffix(ext)) for ext in ('.pdf', '.png')})
    with (args.output / 'plot_provenance_v01.json').open('x') as f:
        json.dump(provenance, f, indent=2)
        f.write('\n')
    assert all((sha(p) == h for p, h in protected_hashes.items()))
    plt.close(fig)
    print(json.dumps(dict(pdf=str(base.with_suffix('.pdf')), png=str(base.with_suffix('.png')), main_points=sum((len(c['K']) for c in plotted)))))
if __name__ == '__main__':
    main()
