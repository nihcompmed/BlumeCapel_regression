"""Restyle the verified S08 mean curves and SEM bands without new selection.

Use an unused --version. Original figures, code, inputs and uncertainty values
are preserved. The historical PDF audit supplies all plotted arrays.
"""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s08_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np
HERE = REPO_ROOT / 'data/figures/supp09'
AUDIT = REPO_ROOT / 'data/figures/supp09/historical_curve_band_audit_v01.json'
SIZE = (7.0, 5.0)
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, legend=10.0, panels=11.0, groups=11.0, annotations=9.0)
METHODS = [('bc_full', 'BC', '#1f77b4'), ('bc_no_sign_entropy', 'BC no sign entropy', '#ff7f0e'), ('bc_vg_variance', 'BC no sign entropy + VG variance', '#2ca02c'), ('vg', 'VG', '#9467bd')]
METRICS = [('hard_minus_soft', '$E_{\\mathrm{hard}}-E_{\\mathrm{soft}}$', (-0.02, 0.34), [0.0, 0.1, 0.2, 0.3], 'linear'), ('effective_coefficient_count', '$(\\sum_i|\\hat\\alpha_i|)^2/\\sum_i\\hat\\alpha_i^2$', (2.0, 250.0), [4.0, 10.0, 30.0, 100.0, 200.0], 'log'), ('largest_l1_share', '$\\max_i|\\hat\\alpha_i|/\\sum_i|\\hat\\alpha_i|$', (0.08, 0.63), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 'linear')]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'lines.linewidth': 0.75, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def text_audit(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent(renderer)
        if not box.width or not box.height:
            continue
        records.append(dict(text=t.get_text(), font_pt=t.get_fontsize(), weight=t.get_fontweight(), bounds_px=list(box.extents), outside_canvas=bool(box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or (box.y1 > fig.bbox.y1))))
    overlaps = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            dx = min(a['bounds_px'][2], b['bounds_px'][2]) - max(a['bounds_px'][0], b['bounds_px'][0])
            dy = min(a['bounds_px'][3], b['bounds_px'][3]) - max(a['bounds_px'][1], b['bounds_px'][1])
            if dx > 0.5 and dy > 0.5:
                overlaps.append(dict(a=a['text'], b=b['text'], intersection_px=[dx, dy]))
    return (records, overlaps)

def build(history):
    fig = plt.figure(figsize=SIZE, dpi=150)
    handles = [Line2D([], [], color=METHODS[i][2], linewidth=0.9, linestyle='-', marker=None, label=METHODS[i][1]) for i in [0, 1, 3, 2]]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.51, 0.944), ncol=2, frameon=False, handlelength=1.8, handletextpad=0.5, columnspacing=1.25, labelspacing=0.6)
    curves, panels = ([], [])
    for row, (dataset, letter, bottom, top) in enumerate([('A1b', '(a)', 2.7, 4.05), ('A2', '(b)', 0.62, 1.97)]):
        fig.text(0.018, (top + 0.12) / SIZE[1], letter, fontsize=11.0, fontweight='bold', va='center')
        grid = fig.add_gridspec(1, 3, left=0.095, right=0.985, bottom=bottom / SIZE[1], top=top / SIZE[1], wspace=0.32)
        for col, (metric, title, limits, ticks, scale) in enumerate(METRICS):
            ax = fig.add_subplot(grid[0, col])
            ax.set_axisbelow(True)
            ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set(xscale='log', yscale=scale, ylim=limits)
            ax.tick_params(length=2.0, width=0.5, pad=2.0)
            ax.tick_params(which='minor', length=0.0)
            ax.xaxis.set_major_locator(FixedLocator([1.0, 2.0, 4.0, 8.0, 16.0]))
            ax.xaxis.set_major_formatter(FixedFormatter(['1', '2', '4', '8', '16']))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FixedFormatter([f'{x:g}' for x in ticks]))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if scale == 'log':
                ax.grid(which='minor', axis='y', color='#B8B8B8', linewidth=0.5, alpha=0.15)
            if row == 0:
                ax.set_title(title, pad=8.0)
                ax.tick_params(labelbottom=False)
            for method, label, color in METHODS:
                selected = [c for c in history['curves'] if c['dataset'] == dataset and c['method'] == method and (c['metric'] == metric)]
                assert len(selected) == 1
                c = selected[0]
                x = np.array(c['gamma'])
                mean, sem = (np.array(c['mean']), np.array(c['sem']))
                low, high = (np.array(c['low']), np.array(c['high']))
                np.testing.assert_allclose(low, mean - sem, rtol=0.0, atol=1e-13)
                np.testing.assert_allclose(high, mean + sem, rtol=0.0, atol=1e-13)
                assert min(low) >= limits[0] and max(high) <= limits[1]
                ax.set_xlim(c['historical_xlim'])
                band = ax.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0.0, zorder=1)
                line, = ax.plot(x, mean, color=color, linewidth=0.75, linestyle='-', marker=None, zorder=3)
                np.testing.assert_array_equal(line.get_xdata(), x)
                np.testing.assert_array_equal(line.get_ydata(), mean)
                expected = np.vstack(([x[0], high[0]], np.column_stack((x, low)), [x[-1], high[-1]], np.column_stack((x[::-1], high[::-1])), [x[0], high[0]]))
                vertices = band.get_paths()[0].vertices
                np.testing.assert_array_equal(vertices, expected)
                curves.append(dict(dataset=dataset, method=method, metric=metric, gamma=x.tolist(), mean=mean.tolist(), sem=sem.tolist(), low=low.tolist(), high=high.tolist(), band_vertices=vertices.tolist(), color=color, linewidth_pt=line.get_linewidth(), marker=line.get_marker(), band_alpha=band.get_alpha()))
            panels.append(dict(dataset=dataset, metric=metric, xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), xscale='log', yscale=scale, yticks=ticks, xticks=[1.0, 2.0, 4.0, 8.0, 16.0]))
    fig.text(0.54, 0.22 / SIZE[1], '$\\gamma$', fontsize=9.5, ha='center', va='center')
    return (fig, curves, panels)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    history = json.loads(AUDIT.read_text())
    for item in history['inputs']:
        assert sha(item['path']) == item['sha256']
    style()
    fig, curves, panels = build(history)
    texts, overlaps = text_audit(fig)
    write_json(out / 'layout_audit_v01.json', dict(text=texts, overlaps=overlaps))
    assert not overlaps, overlaps
    assert not any((t['outside_canvas'] for t in texts))
    stem = f'FigureS08_PRE_uniform_style_v{args.version:02d}'
    for ext in ['pdf', 'png']:
        with (out / f'{stem}.{ext}').open('xb') as stream:
            options = dict(metadata={'Title': 'Figure S8 - soft-hard prediction gap and coefficient concentration', 'Subject': 'Archived means and one SEM across 20 repeats'}) if ext == 'pdf' else dict(dpi=600)
            fig.savefig(stream, format=ext, facecolor='white', **options)
    write_json(out / 'plotted_curves_v01.json', curves)
    font = FontProperties(family='DejaVu Sans', size=9.0)
    glyph_mm = min((TextPath((0, 0), c, prop=font).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    assert glyph_mm >= 2.0
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), historical_audit=dict(path=str(AUDIT), sha256=sha(AUDIT)), inputs=history['inputs'], environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__), size_inches=SIZE, size_mm=[v * 25.4 for v in SIZE], png_dpi=600, fonts_pt=FONTS, font_file=findfont(font), font_file_sha256=sha(findfont(font)), minimum_capital_or_numeral_height_mm=glyph_mm, axes_count=len(fig.axes), curve_count=len(curves), mean_count=672, sem_count=672, colors={m: c for m, _, c in METHODS}, line_width_pt=0.75, method_linestyle='solid', markers='none', axes_tick_width_pt=0.5, tick_length_pt=2.0, tick_padding_pt=2.0, legend_line_width_pt=0.9, band_alpha=0.12, uncertainty=history['uncertainty'], scientific_scope=history['scientific_scope'], selection_caveat=history['selection_caveat'], changes=['Final 7.0 by 5.0 inch canvas and specified fonts/strokes', 'Bare (a) and (b) row-group labels; A1/A2 and training size in caption', 'Green legend states removal of sign entropy as well as VG variance', 'Original mean and SEM values and band opacity retained', 'Prediction-gap upper limit .30 to .34 and largest-share upper limit .58 to .63 to reveal full SEM bands', 'Simplified log-axis ticks; all original gamma coordinates and x bounds retained'], panels=panels, text_overlaps=overlaps, text_outside_canvas=[], guideline_urls=['https://journals.aps.org/authors/style-basics#figures', 'https://journals.aps.org/pre/authors'], guideline_checked_date='2026-12-15', outputs={ext: dict(path=str(out / f'{stem}.{ext}'), sha256=sha(out / f'{stem}.{ext}')) for ext in ['pdf', 'png']}, visual_review='Pending independent PDF rendering and inspection.')
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ['size_inches', 'axes_count', 'curve_count', 'mean_count', 'sem_count', 'text_overlaps']}, indent=2))
if __name__ == '__main__':
    main()
