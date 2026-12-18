"""Replot the historical five-field A1 FigureS07 at final publication size.

Curves come from an audit against the historical PDF and preserved CSVs.
Revision v02 removes text after panel letters and matches Figure02 panel (c) markers.
No refitting, selection, aggregation or uncertainty calculation is performed.
Use an unused --version. All outputs are created exclusively.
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s07_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np
HERE = REPO_ROOT / 'data/figures/supp08'
AUDIT = REPO_ROOT / 'data/figures/supp08/historical_curve_audit_v01.json'
SIZE = (7.0, 4.8)
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, legend=10.0, panels=11.0, groups=11.0, annotations=9.0)
COLORS = {'bc_full': '#1f77b4', 'vg': '#9467bd'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'lines.linewidth': 0.75, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def format_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(length=2.0, width=0.5, pad=2.0)

def text_audit(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = Text.get_window_extent(t, renderer)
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

def add_curve(ax, curve, artists, marker=None, hollow=False, marker_indices=None):
    line, = ax.plot(curve['x'], curve['y'], color=COLORS[curve['method']], linewidth=0.75, linestyle='-', marker=marker, markersize=3.6, markerfacecolor='white' if hollow else COLORS[curve['method']], markeredgecolor=COLORS[curve['method']] if hollow else 'white', markeredgewidth=0.65 if hollow else 0.35, markevery=marker_indices, zorder=3)
    np.testing.assert_array_equal(line.get_xdata(), curve['x'])
    np.testing.assert_array_equal(line.get_ydata(), curve['y'])
    assert line.get_linewidth() == 0.75 and line.get_marker() == (marker or 'None') and (line.get_linestyle() == '-')
    artists.append(dict(kind=curve['kind'], method=curve['method'], gamma_old=curve.get('gamma_old'), metric=curve.get('metric'), x=line.get_xdata().tolist(), y=line.get_ydata().tolist(), color=line.get_color(), linewidth_pt=line.get_linewidth(), marker=line.get_marker(), marker_size_pt=line.get_markersize(), marker_facecolor=line.get_markerfacecolor(), marker_edgecolor=line.get_markeredgecolor(), marker_edgewidth_pt=line.get_markeredgewidth(), marker_indices=marker_indices))

def build(history):
    fig = plt.figure(figsize=SIZE, dpi=150)
    fig.text(0.025, 4.57 / SIZE[1], '(a)', fontsize=11.0, fontweight='bold', va='center')
    handles = [Line2D([], [], color=COLORS[m], linewidth=0.9, linestyle='-', marker=None, label=label) for m, label in [('bc_full', 'BC'), ('vg', 'VG')]]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(0.985, 4.57 / SIZE[1]), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.2, handletextpad=0.5)
    gs = fig.add_gridspec(1, 5, left=0.105, right=0.985, bottom=2.92 / SIZE[1], top=4.1 / SIZE[1], wspace=0.2)
    artists, panels = ([], [])
    for i, gamma in enumerate(history['historical_fields']):
        ax = fig.add_subplot(gs[0, i])
        format_axes(ax)
        for curve in history['curves'][2 * i:2 * i + 2]:
            assert curve['gamma_old'] == gamma
            add_curve(ax, curve, artists)
        ax.axvline(4.0, color='#777777', linestyle=':', linewidth=0.5, zorder=2)
        ax.set(xlim=(1.0, 40.0), ylim=(0.0, 1.02), xticks=[4, 20, 40], yticks=[0.0, 0.5, 1.0])
        ax.yaxis.set_major_formatter(FixedFormatter(['0', '0.5', '1']))
        ax.set_title(f'$\\gamma\\approx{gamma + math.log(2.0):.2f}$', pad=7.0)
        if i == 0:
            ax.set_ylabel('Cumulative mass\n' + '$C(r)$', labelpad=5.0, linespacing=1.05)
        else:
            ax.tick_params(labelleft=False)
        panels.append(dict(kind='mass', gamma_old=gamma, xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim())))
    fig.text(0.545, 2.61 / SIZE[1], 'Coefficient rank $r$', fontsize=9.5, ha='center', va='center')
    fig.text(0.025, 2.2 / SIZE[1], '(b)', fontsize=11.0, fontweight='bold', va='center')
    ax = fig.add_axes([0.105, 0.42 / SIZE[1], 0.88, 1.53 / SIZE[1]])
    format_axes(ax)
    specs = [('o', False, 'BC $\\sum_i m_i$'), ('^', True, 'BC $\\sum_i m_i|2p_i-1|$'), ('s', False, 'VG $\\sum_i m_i$')]
    bottom_handles = []
    for curve, (marker, hollow, label) in zip(history['curves'][10:], specs):
        marker_indices = [i for i, x in enumerate(curve['x']) if i == 0 or any((abs(x - (g + math.log(2.0))) < 1e-12 for g in history['historical_fields']))]
        add_curve(ax, curve, artists, marker=marker, hollow=hollow, marker_indices=marker_indices)
        color = COLORS[curve['method']]
        bottom_handles.append(Line2D([], [], color=color, linewidth=0.9, linestyle='-', marker=marker, markersize=3.6, markerfacecolor='white' if hollow else color, markeredgecolor=color if hollow else 'white', markeredgewidth=0.65 if hollow else 0.35, label=label))
    fig.legend(handles=bottom_handles, loc='center right', bbox_to_anchor=(0.985, 2.2 / SIZE[1]), ncol=3, frameon=False, columnspacing=0.8, handlelength=1.5, handletextpad=0.35)
    ax.set(yscale='log', xlim=(0.75, 16.15), ylim=(0.85, 330.0))
    ax.yaxis.set_major_locator(FixedLocator([1.0, 4.0, 10.0, 30.0, 100.0, 300.0]))
    ax.yaxis.set_major_formatter(FixedFormatter(['1', '4', '10', '30', '100', '300']))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which='minor', length=0.0)
    ax.xaxis.set_major_locator(FixedLocator(list(range(2, 17, 2))))
    ax.set_xlabel('$\\gamma$', labelpad=2.0)
    ax.set_ylabel('Mean summed quantity', labelpad=5.0)
    annotations = []
    panels.append(dict(kind='activity', xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), yscale='log'))
    return (fig, artists, panels, annotations)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    history = json.loads(AUDIT.read_text())
    for item in history['inputs'] + [history['historical_pdf']]:
        assert sha(item['path']) == item['sha256']
    assert history['historical_fields'] == [1.0, 3.0, 7.0, 9.0, 15.0]
    assert history['curve_count'] == 13 and history['plotted_values'] == 484
    style()
    fig, artists, panels, annotations = build(history)
    text, overlaps = text_audit(fig)
    write_json(out / 'layout_audit_v01.json', dict(text=text, overlaps=overlaps))
    assert not overlaps, overlaps
    assert not any((t['outside_canvas'] for t in text))
    stem = f'FigureS07_labels_markers_v{args.version:02d}'
    for ext in ['pdf', 'png']:
        with (out / f'{stem}.{ext}').open('xb') as stream:
            options = dict(metadata={'Title': 'Figure S7 - A1 activity and coefficient concentration', 'Subject': 'Historical five-field means preserved. No uncertainty intervals.'}) if ext == 'pdf' else dict(dpi=600)
            fig.savefig(stream, format=ext, facecolor='white', **options)
    write_json(out / 'plotted_curves_v01.json', artists)
    font = FontProperties(family='DejaVu Sans', size=9.0)
    glyph_mm = min((TextPath((0, 0), c, prop=font).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    assert glyph_mm >= 2.0
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), historical_audit=dict(path=str(AUDIT), sha256=sha(AUDIT)), inputs=history['inputs'], historical_pdf=history['historical_pdf'], environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__), size_inches=SIZE, size_mm=[v * 25.4 for v in SIZE], png_dpi=600, fonts_pt=FONTS, font_file=findfont(font), font_file_sha256=sha(findfont(font)), minimum_capital_or_numeral_height_mm=glyph_mm, axes_count=len(fig.axes), curve_count=len(artists), plotted_values=sum((len(c['y']) for c in artists)), colors=COLORS, line_width_pt=0.75, method_linestyle='solid', markers='Panel (a) none. Panel (b) filled circles, open triangles and filled squares, 3.6 pt.', axes_tick_width_pt=0.5, tick_length_pt=2.0, tick_padding_pt=2.0, legend_line_width_pt=0.9, uncertainty=history['uncertainty'], sample_count_note=history['sample_count_note'], source_list_discrepancy=history['source_list_discrepancy'], scientific_scope=history['scientific_scope'], changes=['Remove A1 and training-size text after (a), retaining them in the caption', 'Remove descriptive heading after (b)', 'Replace direct labels and leaders with a three-entry legend above panel (b)', 'Match Figure02 panel (c) marker shapes, size and fill/edge styles', "Mark the first gamma sample and each of S07's five upper-panel activity fields", 'Preserve all 484 curve values, axes, 7.0 by 4.8 inch canvas, fonts and line widths'], panels=panels, annotations=annotations, text_overlaps=overlaps, text_outside_canvas=[], guideline_urls=['https://journals.aps.org/authors/style-basics#figures', 'https://journals.aps.org/pre/authors'], guideline_checked_date='2026-12-15', accessibility_note='Panel (b) markers distinguish the activity quantities. Panel (a) retains the requested color-only encoding.', outputs={ext: dict(path=str(out / f'{stem}.{ext}'), sha256=sha(out / f'{stem}.{ext}')) for ext in ['pdf', 'png']}, visual_review='Pending independent PDF rendering and inspection.')
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ['size_inches', 'axes_count', 'curve_count', 'plotted_values', 'text_overlaps']}, indent=2))
if __name__ == '__main__':
    main()
