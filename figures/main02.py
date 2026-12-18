"""Restyle former PRE Figure03 as the proposed new main-text Figure02.

Preserves every historical curve value and coordinate, with no refitting,
aggregation or uncertainty calculation. Refuses to overwrite any export.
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_fig02_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main02'
ROOT = REPO_ROOT / 'data/figures/main02'
GAMMAS = [1.0, 3.0, 5.5, 6.0, 9.0, 15.0]
TOP = REPO_ROOT / 'data/figures/main02/gamma_matched_byM_coeff_spectrum_top80_mean_by_dataset_M.csv'
SUMMARY = REPO_ROOT / 'data/figures/main02/gamma_matched_byM_coeff_spectrum_summary_mean_by_dataset_M.csv'
COORDINATES = REPO_ROOT / 'data/figures/main02/A2_M30_six_fields_coordinates_v01.npz'
COORDINATE_AUDIT = REPO_ROOT / 'data/figures/main02/A2_M30_six_fields_coordinates_v01.json'
HISTORICAL = REPO_ROOT / 'data/figures/main02/Figure05_A2_activity_and_coefficient_concentration_larger_labels_v01.json'
STYLE_REFERENCE = REPO_ROOT / 'data/figures/main02/plot_provenance_v01.json'
AGGREGATOR = REPO_ROOT / 'figures/_helpers/coefficient_spectrum.py'
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'columns': 10.0, 'legend': 10.0, 'dataset': 11.0}
COLORS = {'BC': '#1f77b4', 'VG': '#9467bd'}
MARKERS = {'BC': 'o', 'VG': 's'}
WIDTH = 1.1
MARKER_SIZE = 3.6
SIZE = [7.0, 6.0]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def signature(values):
    a = np.ascontiguousarray(values, dtype=float)
    return {'shape': list(a.shape), 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}

def write_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')

def text_audit(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        b = t.get_window_extent(renderer)
        if b.width == 0 or b.height == 0:
            continue
        records.append({'text': t.get_text(), 'font_pt': t.get_fontsize(), 'bounds_px': list(b.extents), 'outside_canvas': bool(b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or (b.y1 > fig.bbox.y1))})
    overlaps = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            dx = min(a['bounds_px'][2], b['bounds_px'][2]) - max(a['bounds_px'][0], b['bounds_px'][0])
            dy = min(a['bounds_px'][3], b['bounds_px'][3]) - max(a['bounds_px'][1], b['bounds_px'][1])
            if dx > 0.5 and dy > 0.5:
                overlaps.append({'a': a['text'], 'b': b['text'], 'intersection_px': [dx, dy]})
    return (records, overlaps)

def curve_style(color, marker, hollow=False):
    return dict(color=color, marker=marker, markersize=MARKER_SIZE, markerfacecolor='white' if hollow else color, markeredgecolor=color if hollow else 'white', markeredgewidth=0.65 if hollow else 0.35, linewidth=WIDTH, linestyle='-')

def panel_label(fig, y_inches, letter):
    fig.text(0.025, y_inches / SIZE[1], f'({letter})', fontsize=FONTS['dataset'], fontweight='bold', va='center')

def format_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
    ax.tick_params(length=2.0, pad=2.0, width=0.5)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, type=int)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'Figure02_A2_activity_larger_points_v{args.version:02d}'
    reference = json.loads(STYLE_REFERENCE.read_text())
    assert reference['fonts_pt'] == FONTS
    assert all((reference['colors'][m] == c for m, c in COLORS.items()))
    assert reference['curve_linewidth_pt'] == WIDTH and reference['marker_size_pt'] == MARKER_SIZE
    historical = json.loads(HISTORICAL.read_text())['scientific_signature']
    coordinate_audit = json.loads(COORDINATE_AUDIT.read_text())
    assert sha(COORDINATES) == coordinate_audit['output_sha256']
    manifest = json.loads((REPO_ROOT / 'data/figures/main02/manifest_v01.json').read_text())
    for path in [TOP, SUMMARY]:
        assert sha(path) == next((i['sha256'] for i in manifest['inputs'] if i['source'].endswith(path.name)))
    top = pd.read_csv(TOP)
    top = top[top.dataset.eq('A2') & top.M.eq(30) & top.method.isin(['bc_full', 'vg']) & top.gamma_bc_old.isin(GAMMAS) & top['rank'].le(40)].copy()
    summary = pd.read_csv(SUMMARY)
    summary = summary[summary.dataset.eq('A2') & summary.M.eq(30) & summary.method.isin(['bc_full', 'vg'])].copy()
    summary['gamma_reported'] = summary.gamma_bc_old + math.log(2.0)
    assert len(top) == 480 and len(summary) == 56
    assert top.n.eq(200).all() and summary.n.eq(200).all()
    coords = np.load(COORDINATES, allow_pickle=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FONTS['ticks'], 'axes.labelsize': FONTS['axis_labels'], 'axes.titlesize': FONTS['columns'], 'xtick.labelsize': FONTS['ticks'], 'ytick.labelsize': FONTS['ticks'], 'legend.fontsize': FONTS['legend'], 'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=SIZE, dpi=150)
    panel_label(fig, 5.82, 'a')
    handles = [Line2D([], [], label=m, **curve_style(COLORS[m], MARKERS[m])) for m in ['BC', 'VG']]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(0.985, 5.82 / SIZE[1]), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.1)
    grids = [fig.add_gridspec(1, 6, left=0.1, right=0.985, bottom=lo / SIZE[1], top=hi / SIZE[1], wspace=0.18) for lo, hi in [(4.3, 5.36), (2.3, 3.4)]]
    curves, clouds, panels = ([], [], [])
    for i, gamma in enumerate(GAMMAS):
        ax = fig.add_subplot(grids[0][0, i])
        format_axes(ax)
        for j, (method, label) in enumerate([('bc_full', 'BC'), ('vg', 'VG')]):
            sub = top[top.gamma_bc_old.eq(gamma) & top.method.eq(method)].sort_values('rank')
            line, = ax.plot(sub['rank'], sub.cum_l1_frac_mean, markevery=[3, 19, 39], **curve_style(COLORS[label], MARKERS[label]))
            xy = line.get_xydata()
            assert signature(xy) == historical[i]['lines'][j]['xy']
            curves.append({'kind': 'coefficient_mass', 'gamma_bc_old': gamma, 'method': method, 'x': xy[:, 0].tolist(), 'y': xy[:, 1].tolist(), 'signature': signature(xy), 'color': line.get_color(), 'marker': line.get_marker(), 'marker_size_pt': line.get_markersize(), 'line_width_pt': line.get_linewidth()})
        ax.axvline(4.0, color='#777777', linestyle=':', linewidth=0.65)
        ax.set(xlim=(0.0, 42.0), ylim=(0.0, 1.03), xticks=[4, 20, 40], yticks=[0.0, 0.5, 1.0])
        ax.set_title(f'$\\gamma\\approx{gamma + math.log(2.0):.2f}$', pad=6.0)
        if i == 0:
            ax.set_ylabel('$C(r)$', labelpad=5.0)
        else:
            ax.tick_params(labelleft=False)
        panels.append({'kind': 'coefficient_mass', 'gamma_bc_old': gamma, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim())})
    fig.text(0.54, 4.05 / SIZE[1], 'Coefficient rank $r$', fontsize=9.5, ha='center', va='center')
    panel_label(fig, 3.72, 'b')
    layers = [('wrong_block', '#737373', 4.0, 0.4, 'Inactive block'), ('correct_block_substitute', '#2ca02c', 2.25, 0.2, 'Same active block'), ('true_feature', '#d62728', 9.0, 0.85, 'True feature')]
    category_handles = [Line2D([], [], color=color, marker='o', linestyle='None', markersize=3.6, label=label) for _, color, _, _, label in layers]
    fig.legend(handles=category_handles, loc='center right', bbox_to_anchor=(0.995, 3.54 / SIZE[1]), ncol=3, frameon=False, handletextpad=0.25, handlelength=0.7, columnspacing=0.8)
    for i, gamma in enumerate(GAMMAS):
        ax = fig.add_subplot(grids[1][0, i])
        format_axes(ax)
        for j, (category, color, size, alpha, label) in enumerate(layers):
            points = coords[f'gamma_{i}_{category}']
            artist = ax.scatter(points[:, 0], points[:, 1], s=size, c=color, alpha=alpha, linewidths=0.0, rasterized=True, zorder=2 + j)
            sig = signature(artist.get_offsets())
            assert sig == historical[6 + i]['collections'][j]['offsets']
            clouds.append({'gamma_bc_old': gamma, 'category': category, 'signature': sig, 'point_area_pt2': size, 'alpha': alpha, 'color': color})
        ax.axhline(0.0, color='#777777', linestyle=':', linewidth=0.65)
        ax.set(xlim=(-0.03, 1.03), ylim=(-1.05, 1.05), xticks=[0.0, 0.5, 1.0], yticks=[-1.0, 0.0, 1.0])
        ax.xaxis.set_major_formatter(FixedFormatter(['0', '0.5', '1']))
        if i == 0:
            ax.set_ylabel('$2p_i-1$', labelpad=5.0)
        else:
            ax.tick_params(labelleft=False)
        panels.append({'kind': 'coordinates', 'gamma_bc_old': gamma, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim())})
    fig.text(0.54, 2.0 / SIZE[1], 'Activity $m_i$', fontsize=9.5, ha='center', va='center')
    panel_label(fig, 1.76, 'c')
    ax = fig.add_axes([0.1, 0.37 / SIZE[1], 0.885, 1.06 / SIZE[1]])
    format_axes(ax)
    specs = [('bc_full', 'sum_m_mean', 'BC', 'o', False, 'BC $\\sum_i m_i$'), ('bc_full', 'sum_abs_mq_mean', 'BC', '^', True, 'BC $\\sum_i m_i|2p_i-1|$'), ('vg', 'sum_m_mean', 'VG', 's', False, 'VG $\\sum_i m_i$')]
    bottom_handles = []
    for j, (method, metric, label, marker, hollow, legend_label) in enumerate(specs):
        sub = summary[summary.method.eq(method)].sort_values('gamma_reported')
        marker_indices = [i for i, g in enumerate(sub.gamma_bc_old) if g in GAMMAS or i == 0]
        line, = ax.plot(sub.gamma_reported, sub[metric], markevery=marker_indices, **curve_style(COLORS[label], marker, hollow))
        xy = line.get_xydata()
        assert signature(xy) == historical[12]['lines'][j]['xy']
        curves.append({'kind': 'summed_activity', 'method': method, 'metric': metric, 'x': xy[:, 0].tolist(), 'y': xy[:, 1].tolist(), 'signature': signature(xy), 'color': line.get_color(), 'marker': line.get_marker(), 'marker_size_pt': line.get_markersize(), 'line_width_pt': line.get_linewidth()})
        bottom_handles.append(Line2D([], [], label=legend_label, **curve_style(COLORS[label], marker, hollow)))
    ax.set(yscale='log', ylim=(0.85, 330.0), xlim=(0.75, 16.15), xticks=[2, 4, 6, 8, 10, 12, 14, 16])
    ax.yaxis.set_major_locator(FixedLocator([1.0, 4.0, 10.0, 30.0, 100.0, 300.0]))
    ax.yaxis.set_major_formatter(FixedFormatter(['1', '4', '10', '30', '100', '300']))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which='minor', length=0.0)
    ax.set_xlabel('$\\gamma$', labelpad=1.0)
    ax.set_ylabel('Mean activity', labelpad=5.0)
    fig.legend(handles=bottom_handles, loc='center right', bbox_to_anchor=(0.995, 1.64 / SIZE[1]), ncol=3, frameon=False, columnspacing=0.8, handlelength=1.5, handletextpad=0.35)
    panels.append({'kind': 'summed_activity', 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()), 'yscale': 'log'})
    texts, overlaps = text_audit(fig)
    write_json(out / 'layout_audit_v01.json', {'texts': texts, 'overlaps': overlaps})
    assert not any((t['outside_canvas'] for t in texts)), 'Text outside canvas'
    assert not overlaps, f'Text overlap: {overlaps}'
    for ext, opts in [('png', {'dpi': 600}), ('pdf', {'dpi': 600, 'metadata': {'Title': 'A2 activity and coefficient concentration', 'Subject': 'Proposed main-text Figure02, formerly Figure03'}})]:
        with (out / f'{stem}.{ext}').open('xb') as stream:
            fig.savefig(stream, format=ext, **opts)
    top.to_csv(out / 'selected_coefficient_mass_v01.csv', index=False, mode='x')
    summary.to_csv(out / 'selected_activity_summary_v01.csv', index=False, mode='x')
    write_json(out / 'plotted_arrays_v01.json', {'curves': curves, 'clouds': clouds})
    fp = FontProperties(family='DejaVu Sans', size=9.0)
    glyph_height = min((TextPath((0, 0), c, prop=fp).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    report = {'source_manuscript_figure': 3, 'proposed_main_text_figure': 2, 'scope': 'Improve coordinate-category visibility in panel (b) through larger symbols and stronger contrast. Manuscripts unchanged.', 'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], 'script_sha256': sha(__file__), 'environment': {'python': sys.version, 'platform': platform.platform(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}, 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in [TOP, SUMMARY, COORDINATES, COORDINATE_AUDIT, HISTORICAL, STYLE_REFERENCE, AGGREGATOR]], 'size_inches': SIZE, 'png_dpi': 600, 'pdf_scatter_dpi': 600, 'fonts_pt': FONTS, 'font_file': findfont(fp), 'font_file_sha256': sha(findfont(fp)), 'minimum_capital_or_numeral_height_mm': glyph_height, 'method_colors': COLORS, 'curve_linewidth_pt': WIDTH, 'curve_marker_size_pt': MARKER_SIZE, 'coordinate_point_areas_pt2': {cat: size for cat, _, size, _, _ in layers}, 'coordinate_alpha': {cat: alpha for cat, _, _, alpha, _ in layers}, 'source_fields': GAMMAS, 'reported_fields': [g + math.log(2.0) for g in GAMMAS], 'gamma_display': 'Rounded reported gamma in headings. Underlying gamma is original field plus ln(2).', 'uncertainty': 'No uncertainty bands are added. The archived SE columns pool fitted path states including shared data repeats, and are not repeat-level SEMs comparable to Figure01.', 'state_count_per_method_and_field': 200, 'coordinate_count': sum((c['signature']['shape'][0] for c in clouds)), 'historical_curve_hash_matches': len(curves), 'historical_coordinate_hash_matches': len(clouds), 'panels': panels, 'text_overlaps': overlaps, 'text_outside_canvas': [], 'scientific_changes': 'None. All 564 curve values and 720000 coordinate pairs match the historical scientific signatures exactly.', 'rendering_changes': 'Relative to lower-legends v04, panel (b) red point area increases from 3 to 9 pt^2 with alpha 0.85. Green increases from 0.45 to 2.25 pt^2 with alpha 0.20. Gray increases from 0.5 to 4 pt^2, darkens from #B8B8B8 to #737373, and uses alpha 0.40. The gray legend swatch matches. Layer order is retained, gray below green below red. All coordinates, curve data, text, axes, and legend positions remain unchanged.', 'legend_centers_inches_from_bottom': {'a': 5.82, 'b': 3.54, 'c': 1.64}, 'outputs': {ext: sha(out / f'{stem}.{ext}') for ext in ['png', 'pdf']}, 'visual_review': 'Pending PDF rendering.'}
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({'out': str(out), 'axes': len(panels), 'curves': len(curves), 'coordinate_points': report['coordinate_count'], 'text_overlaps': overlaps}, indent=2))
if __name__ == '__main__':
    main()
