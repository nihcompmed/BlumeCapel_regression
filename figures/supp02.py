"""Restyle S02 from archived slices without running any optimization.

The broad and fine samples, crossing interpolation, sampled exact maximum,
zoom limits, branch values, and discontinuous activity segments follow the
archived plotting source. Separate BC and VG curves use their saved values.
Revision v06 moves the method legend into panel (a) and parameters to the caption.
This is the user-requested exception to the original equal-width solid style.
Run with an unused version number. Existing exports are never replaced.
"""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import ast
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s02_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
HERE = REPO_ROOT / 'data/figures/supp02'
INPUT = REPO_ROOT / 'data/figures/supp02'
SOURCE = REPO_ROOT / 'figures/_helpers/branch_crossing.py'
SUMMARY = REPO_ROOT / 'data/figures/supp02/toy_kink_three_panel_beta4_currentgamma10_summary.json'
WIDTH, HEIGHT = (7.0, 5.5)
COLORS = {'Exact': '#e69f00', 'BC': '#1f77b4', 'VG': '#c77dff', 'LASSO': '#ff7f0e', 'SCAD': '#d62728', 'MCP': '#2ca02c'}
METHOD_WIDTHS = {'Exact': 4.0, 'BC': 2.5, 'VG': 1.2}
BRANCH_WIDTH = 2.0
PANEL_A_WIDTHS = {'Exact': 4.0, 'BC': 2.5, 'VG': 1.2}
METHOD_STYLES = {'Exact': '-', 'BC': '-', 'VG': (0, (6, 3))}
BRANCH_COLORS = {'two_feature': '#009e73', 'feature1_only': '#d55e00'}
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, legend=10.0, panels=11.0, groups=11.0, annotations=9.0)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def array_signature(values):
    a = np.ascontiguousarray(np.asarray(values, dtype=float))
    return dict(shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())

def read_slice(region):
    path = INPUT / f'toy_kink_three_panel_beta4_currentgamma10_{region}.csv.gz'
    with gzip.open(path, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    numeric = {}
    for key in rows[0]:
        if key not in ('bc_branch', 'vg_branch'):
            numeric[key] = np.array([float(row[key]) for row in rows], dtype=float)
    expected_points = {'broad': 401, 'fine': 1201}[region]
    assert len(rows) == expected_points
    assert np.all(np.diff(numeric['w1']) > 0)
    for key, value in [('w2', 4.2), ('gamma', 10.0), ('delta', 0.0), ('beta', 4.0)]:
        assert np.all(numeric[key] == value)
    assert all((row['bc_branch'] == row['vg_branch'] for row in rows))
    return (numeric, path)

def historical_functions():
    tree = ast.parse(SOURCE.read_text())
    names = {'crossing_location', 'exact_local_maximum'}
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    namespace = {'np': np}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'lines.linewidth': 0.75, 'lines.markersize': 0.0, 'errorbar.capsize': 1.2, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def inspect_text(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        b = t.get_window_extent(renderer)
        if b.width == 0 or b.height == 0:
            continue
        records.append(dict(text=t.get_text(), size_pt=t.get_fontsize(), weight=t.get_fontweight(), rotation=t.get_rotation(), bounds_px=list(b.extents), outside=bool(b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or (b.y1 > fig.bbox.height))))
    overlaps = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            x = min(a['bounds_px'][2], b['bounds_px'][2]) - max(a['bounds_px'][0], b['bounds_px'][0])
            y = min(a['bounds_px'][3], b['bounds_px'][3]) - max(a['bounds_px'][1], b['bounds_px'][1])
            if x > 0.5 and y > 0.5:
                overlaps.append([a['text'], b['text'], x, y])
    return (records, overlaps)

def build(broad, fine, crossing, interval, exact_max):
    style()
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=150)
    boxes = [[0.62, 3.25, 6.2, 1.95], [0.62, 0.55, 2.55, 1.55], [4.27, 0.55, 2.55, 1.55]]
    axes = [fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT]) for x, y, w, h in boxes]
    a, b, c = axes
    curves = []

    def plot(ax, region, column, method, mask=None, role='method', **kwargs):
        data = broad if region == 'broad' else fine
        indices = np.arange(len(data['w1'])) if mask is None else np.flatnonzero(mask)
        x, y = (data['w1'][indices], data[column][indices])
        linewidth = kwargs.pop('lw', METHOD_WIDTHS[method] if role == 'method' else BRANCH_WIDTH)
        linestyle = kwargs.pop('ls', METHOD_STYLES[method] if role == 'method' else '--')
        line, = ax.plot(x, y, lw=linewidth, ls=linestyle, marker=None, solid_capstyle='butt', dash_capstyle='butt', **kwargs)
        curves.append(dict(panel='abc'[axes.index(ax)], region=region, column=column, method=method, role=role, indices=indices.tolist(), x=array_signature(line.get_xdata()), y=array_signature(line.get_ydata()), color=line.get_color(), linewidth_pt=line.get_linewidth(), linestyle=line.get_linestyle(), marker=line.get_marker()))
        return line
    for method, column in [('Exact', 'exact_nll'), ('BC', 'bc_value'), ('VG', 'vg_value_aligned')]:
        plot(a, 'broad', column, method, color=COLORS[method], lw=PANEL_A_WIDTHS[method])
    a.axvline(crossing, color=COLORS['BC'], lw=0.55, ls='--', dashes=(2, 2))
    a.set_xlim(0.5, 4.5)
    a.set_xticks(np.arange(0.5, 4.51, 0.5))
    a.set_yticks([40, 60, 80, 100])
    a.set_ylabel('$F$', rotation=0, ha='right', va='center', labelpad=8.0)
    two = plot(b, 'fine', 'bc_both_value', 'BC', role='competing branch', color=BRANCH_COLORS['two_feature'], ls='--')
    one = plot(b, 'fine', 'bc_feature1_value', 'BC', role='competing branch', color=BRANCH_COLORS['feature1_only'], ls='-.')
    plot(b, 'fine', 'exact_nll', 'Exact', color=COLORS['Exact'])
    max_line = b.axvline(exact_max, color=COLORS['Exact'], lw=0.55, ls=':', dashes=(1, 2))
    cross_line = b.axvline(crossing, color=COLORS['BC'], lw=0.55, ls='--', dashes=(2, 2))
    b.axvspan(*interval, color=COLORS['BC'], alpha=0.1, lw=0)
    lo, hi = (crossing - 0.0035, crossing + 0.0035)
    mask = (fine['w1'] >= lo) & (fine['w1'] <= hi)
    values = np.concatenate([fine[key][mask] for key in ('bc_both_value', 'bc_feature1_value', 'exact_nll')])
    values = values[np.isfinite(values)]
    pad = max(0.04, 0.08 * (values.max() - values.min()))
    b.set_ylim(float(values.min() - pad), float(values.max() + pad))
    b.set_ylabel('$F$', rotation=0, ha='right', va='center', labelpad=8.0)
    b.set_yticks([76.4, 76.6, 76.8, 77.0, 77.2, 77.4])
    plot(c, 'fine', 'exact_activity2', 'Exact', color=COLORS['Exact'])
    left, right = (fine['w1'] <= interval[0], fine['w1'] >= interval[1])
    for method, column in [('BC', 'bc_m2'), ('VG', 'vg_m2')]:
        for segment in [left, right]:
            plot(c, 'fine', column, method, mask=segment, color=COLORS[method])
    c.axvline(crossing, color=COLORS['BC'], lw=0.55, ls='--', dashes=(2, 2))
    c.axvspan(*interval, color=COLORS['BC'], alpha=0.1, lw=0)
    c.set_ylim(-0.04, 1.04)
    c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    c.set_ylabel('Activity', rotation=0, ha='right', va='center', labelpad=7.0)
    c.text(0.035, 0.8, 'BC/VG overlap', transform=c.transAxes, fontsize=9.0, ha='left', va='center')
    for ax in [b, c]:
        ax.set_xlim(lo, hi)
        ax.set_xticks([2.055, 2.057, 2.059, 2.061])
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    for ax in axes:
        ax.set_xlabel('$w_1$', labelpad=4.0)
        ax.tick_params(length=2.0, pad=2.0, width=0.5)
        ax.grid(True, color='0.90', lw=0.5)
        ax.set_axisbelow(True)
    for letter, title, x, y in [('a', 'Complete slice', 0.62, 5.28), ('b', 'Branch crossing', 0.62, 2.18), ('c', 'Feature-2 activity', 4.27, 2.18)]:
        fig.text(x / WIDTH, y / HEIGHT, f'({letter})', fontsize=11.0, fontweight='bold', ha='left', va='bottom')
        fig.text((x + 0.32) / WIDTH, y / HEIGHT, title, fontsize=10.0, fontweight='regular', ha='left', va='bottom')
    method_handles = [Line2D([], [], color=COLORS[name], lw=PANEL_A_WIDTHS[name], ls=METHOD_STYLES[name], label=name) for name in ('Exact', 'BC', 'VG')]
    a.legend(handles=method_handles, loc='upper left', bbox_to_anchor=(0.02, 0.97), ncol=3, frameon=False, borderaxespad=0.0, handlelength=1.6, columnspacing=1.2)
    guide_handles = [Line2D([], [], color=BRANCH_COLORS['two_feature'], ls='--', lw=BRANCH_WIDTH, label='Two-feature branch'), Line2D([], [], color=BRANCH_COLORS['feature1_only'], ls='-.', lw=BRANCH_WIDTH, label='Feature-1-only branch'), Line2D([], [], color=COLORS['Exact'], ls=':', lw=0.9, label='Exact maximum'), Line2D([], [], color=COLORS['BC'], ls='--', lw=0.9, label='BC/VG crossing')]
    fig.legend(handles=guide_handles, loc='center', bbox_to_anchor=(0.53, 2.63 / HEIGHT), ncol=2, frameon=False, handlelength=1.7, columnspacing=2.5, labelspacing=0.4)
    axis_records = [dict(panel=letter, box_inches=box, xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim())) for letter, box, ax in zip('abc', boxes, axes)]
    return (fig, curves, axis_records)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    manifest = json.loads((REPO_ROOT / 'data/figures/supp02/manifest_v01.json').read_text())
    inputs = []
    for item in manifest['copies']:
        path = REPO_ROOT / item['copy']
        assert sha(path) == item['sha256'], path
        inputs.append(dict(path=str(path), sha256=sha(path)))
    broad, broad_path = read_slice('broad')
    fine, fine_path = read_slice('fine')
    pure = historical_functions()
    crossing, interval = pure['crossing_location'](fine)
    exact_max = pure['exact_local_maximum'](fine, crossing)
    summary = json.loads(SUMMARY.read_text())
    assert crossing == summary['crossing_x'] and list(interval) == summary['crossing_interval']
    max_f_difference = float(np.max(np.abs(fine['bc_value'] - fine['vg_value_aligned'])))
    assert max_f_difference == summary['max_abs_bc_minus_vg_aligned_fine']
    fig, curves, axes = build(broad, fine, crossing, interval, exact_max)
    texts, overlaps = inspect_text(fig)
    assert not any((t['outside'] for t in texts)), 'Clipped text'
    assert not overlaps, f'Text overlaps: {overlaps}'
    stem = f'FigureS02_inside_legend_v{args.version:02d}'
    for ext, options in [('pdf', dict(metadata={'Title': 'Supplementary Figure S2'})), ('png', dict(dpi=600))]:
        with (out / f'{stem}.{ext}').open('xb') as f:
            fig.savefig(f, format=ext, **options)
    arrays = {f'{region}_{key}': value for region, data in [('broad', broad), ('fine', fine)] for key, value in data.items()}
    with (out / 'plotted_values_v01.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), inputs=inputs, size_inches=[WIDTH, HEIGHT], png_dpi=600, pdf_fonttype=42, fonts_pt=FONTS, colors=COLORS, crossing_x=crossing, crossing_interval=list(interval), exact_maximum_sampled_x=exact_max, crossing_interval_meaning='Adjacent fine-grid samples bracketing a branch-value sign change; not a confidence interval.', statistical_uncertainty='No SEM or statistical confidence interval is plotted.', max_abs_bc_minus_vg_aligned_fine=max_f_difference, max_abs_bc_minus_vg_activity_fine=float(np.max(np.abs(fine['bc_m2'] - fine['vg_m2']))), method_curve_widths_pt=METHOD_WIDTHS, panel_a_widths_pt=PANEL_A_WIDTHS, method_curve_styles=METHOD_STYLES, method_curves_without_markers=True, method_legend_widths_pt=PANEL_A_WIDTHS, method_legend_location='Panel (a), upper left', parameters_in_caption_only=True, reference_legend_width_pt=0.9, branch_curve_width_pt=BRANCH_WIDTH, branch_legend_width_pt=BRANCH_WIDTH, branch_colors=BRANCH_COLORS, style_exception='User requested thicker curves in all panels and much brighter VG purple. VG uses #c77dff in this figure and its legend.', axes_and_tick_width_pt=0.5, tick_length_pt=2.0, tick_padding_pt=2.0, source_data_files={'broad': str(broad_path), 'fine': str(fine_path)}, curves=curves, axes=axes, text_records=texts, text_overlaps=overlaps, clipped_text_count=0, changes=['Final-size font hierarchy and fixed 7.0-inch width', 'Three panels labeled (a), (b), (c)', 'Horizontal y-axis labels', 'Method legend inside upper-left panel (a); parameters retained in caption', 'Panel (a) made 0.25 inches taller using freed header space; fixed 7.0 by 5.5 inch canvas', 'All panels and method legend use Exact gold 4.0 pt, BC blue 2.5 pt, VG bright purple dashed 1.2 pt', 'VG changed from #9467bd to #c77dff throughout this figure', 'Panel (b) local branches and their legend samples increased to 2.0 pt', 'Both archived BC and VG curves plotted separately in (a) and (c)', 'Two-feature branch teal dashed; feature-1-only branch vermilion dash-dot; exact-maximum guide gold', 'Activity endpoint markers removed, retaining the original break', 'Crossing guide and numerical bracket shaded blue; no new statistical uncertainty', 'Four readable zoom x ticks, no offset notation', 'No tight bounding-box export'], environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__), numerical_optimization_executed=False, outputs={ext: sha(out / f'{stem}.{ext}') for ext in ('pdf', 'png')}, arrays_sha256=sha(out / 'plotted_values_v01.npz'))
    for item in inputs:
        assert sha(item['path']) == item['sha256']
    with (out / 'plot_provenance_v01.json').open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(dict(output_directory=str(out), size_inches=[WIDTH, HEIGHT], crossing_x=crossing, crossing_interval=list(interval), exact_maximum_sampled_x=exact_max, text_overlaps=overlaps), indent=2))
    plt.close(fig)
if __name__ == '__main__':
    main()
