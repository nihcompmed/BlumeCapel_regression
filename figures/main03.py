"""Restyle the corrected objective-term ablation summaries without new selection or fitting."""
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_fig03_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, FormatStrFormatter
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main03'
ROOT = REPO_ROOT / 'data/figures/main03'
SUMMARY = REPO_ROOT / 'data/figures/main03/Figure04_gamma_ablation_test_independent_legend_codex-edited_v01_summary.csv'
SELECTED = REPO_ROOT / 'data/figures/main03/Figure04_gamma_ablation_test_independent_legend_codex-edited_v01_selected_rows.csv'
HISTORY = REPO_ROOT / 'data/figures/main03/Figure04_gamma_ablation_test_independent_legend_codex-edited_v01_provenance.json'
STYLE = REPO_ROOT / 'data/figures/main03/plot_provenance_v01.json'
SIZE = [7.0, 5.3]
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'columns': 10.0, 'legend': 10.0, 'dataset': 11.0}
METHODS = [('bc_full', 'BC', '#1f77b4', 'o'), ('bc_no_sign_entropy', 'BC no sign entropy', '#ff7f0e', '^'), ('bc_vg_variance', 'BC no sign entropy + VG variance', '#2ca02c', 'D'), ('vg', 'VG', '#9467bd', 's')]
METRICS = [('test_hard_err', 'Normalized\nRMSE', (0.05, 1.05), [0.1, 0.3, 0.5, 0.7, 0.9], 'linear'), ('exact_f1', 'Exact-support\n$F_1$', (-0.02, 0.7), [0.0, 0.25, 0.5, 0.7], 'linear'), ('block_f1', 'Block-level\n$F_1$', (0.45, 1.02), [0.5, 0.75, 1.0], 'linear'), ('K', 'Support size\n$K_{\\mathrm{hard}}$', (0.85, 230.0), [1.0, 2.0, 4.0, 10.0, 100.0, 200.0], 'log'), ('weighted_sign_uncertainty', 'Weighted sign\nuncertainty', (-0.02, 1.02), [0.0, 0.25, 0.5, 0.75, 1.0], 'linear')]
WIDTH, MARKER_SIZE, BAND_ALPHA = (1.1, 3.6, 0.18)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')

def signature(a):
    a = np.ascontiguousarray(a, dtype=float)
    return {'shape': list(a.shape), 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}

def text_audit(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if not box.width or not box.height:
            continue
        records.append({'text': text.get_text(), 'font_pt': text.get_fontsize(), 'bounds_px': list(box.extents), 'outside_canvas': bool(box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or (box.y1 > fig.bbox.y1))})
    overlaps = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            dx = min(a['bounds_px'][2], b['bounds_px'][2]) - max(a['bounds_px'][0], b['bounds_px'][0])
            dy = min(a['bounds_px'][3], b['bounds_px'][3]) - max(a['bounds_px'][1], b['bounds_px'][1])
            if dx > 0.5 and dy > 0.5:
                overlaps.append({'a': a['text'], 'b': b['text'], 'intersection_px': [dx, dy]})
    return (records, overlaps)

def line_style(color, marker):
    return dict(color=color, marker=marker, markersize=MARKER_SIZE, markeredgecolor='white', markeredgewidth=0.35, linewidth=WIDTH, linestyle='-')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'Figure03_objective_ablations_PRE_v{args.version:02d}'
    manifest = json.loads((REPO_ROOT / 'data/figures/main03/manifest_v01.json').read_text())
    for path in [SUMMARY, SELECTED, HISTORY]:
        expected = next((x['sha256'] for x in manifest['copies'] if x['copy'].endswith(path.name)))
        assert sha(path) == expected
    style = json.loads(STYLE.read_text())
    assert style['fonts_pt'] == FONTS
    assert style['curve_linewidth_pt'] == WIDTH and style['marker_size_pt'] == MARKER_SIZE
    assert style['colors']['BC'] == METHODS[0][2] and style['colors']['VG'] == METHODS[-1][2]
    summary = pd.read_csv(SUMMARY)
    assert len(summary) == 224 and summary.n.eq(20).all()
    assert not summary.duplicated(['dataset', 'method', 'gamma_reported']).any()
    assert summary.groupby(['dataset', 'method']).size().eq(28).all()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.titlesize': 10.0, 'axes.labelsize': 9.5, 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=SIZE, dpi=150)
    handles = [Line2D([], [], label=METHODS[i][1], **line_style(METHODS[i][2], METHODS[i][3])) for i in [0, 1, 3, 2]]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.52, 5.02 / SIZE[1]), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.3, handletextpad=0.5, labelspacing=0.55)
    curves, panels = ([], [])
    for row, (dataset, name, bottom, top) in enumerate([('A1b', 'A1', 2.7, 4.15), ('A2', 'A2', 0.65, 2.1)]):
        grid = fig.add_gridspec(1, 5, left=0.075, right=0.985, bottom=bottom / SIZE[1], top=top / SIZE[1], wspace=0.43)
        fig.text(0.018, (bottom + top) / 2 / SIZE[1], name, rotation=90, fontsize=11.0, fontweight='bold', va='center', ha='center')
        for col, (metric, title, limits, ticks, scale) in enumerate(METRICS):
            ax = fig.add_subplot(grid[0, col])
            ax.set_axisbelow(True)
            ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
            for side in ['top', 'right']:
                ax.spines[side].set_visible(False)
            ax.tick_params(length=2.0, pad=2.0, width=0.5)
            ax.set(xscale='log', yscale=scale, xlim=(0.85, 17.5), ylim=limits)
            ax.xaxis.set_major_locator(FixedLocator([1.0, 2.0, 4.0, 8.0, 16.0]))
            ax.xaxis.set_major_formatter(FixedFormatter(['1', '2', '4', '8', '16']))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(which='minor', length=0.0)
            for method, label, color, marker in METHODS:
                sub = summary[summary.dataset.eq(dataset) & summary.method.eq(method)].sort_values('gamma_reported')
                x = sub.gamma_reported.to_numpy()
                mean, sem = (sub[metric + '_mean'].to_numpy(), sub[metric + '_sem'].to_numpy())
                low, high = (mean - sem, mean + sem)
                assert np.isfinite(np.column_stack([x, mean, sem])).all()
                assert (sem >= 0).all() and (low >= limits[0]).all() and (high <= limits[1]).all()
                band = ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA, linewidth=0.0, zorder=1)
                line, = ax.plot(x, mean, markevery=[0, 6, 12, 20, 27], zorder=3, **line_style(color, marker))
                assert np.array_equal(line.get_xydata(), np.column_stack([x, mean]))
                curves.append({'dataset': dataset, 'method': method, 'metric': metric, 'x': x.tolist(), 'mean': mean.tolist(), 'sem': sem.tolist(), 'lower': low.tolist(), 'upper': high.tolist(), 'xy_signature': signature(line.get_xydata()), 'band_signature': signature(band.get_paths()[0].vertices), 'color': color, 'marker': marker, 'line_width_pt': WIDTH, 'marker_size_pt': MARKER_SIZE, 'band_alpha': BAND_ALPHA})
            box = ax.get_position()
            fig.text(box.x0, (top + 0.12) / SIZE[1], f'({chr(97 + row * 5 + col)})', fontsize=11.0, fontweight='bold', ha='left', va='center')
            if row == 0:
                fig.text((box.x0 + box.x1) / 2, 4.55 / SIZE[1], title, fontsize=10.0, ha='center', va='center', linespacing=1.1)
            panels.append({'dataset': dataset, 'metric': metric, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()), 'xscale': ax.get_xscale(), 'yscale': ax.get_yscale(), 'bounds_inches': [v * s for v, s in zip(box.bounds, SIZE * 2)]})
    fig.text(0.53, 0.23 / SIZE[1], 'Sparsity field $\\gamma$', fontsize=9.5, ha='center', va='center')
    texts, overlaps = text_audit(fig)
    marker_clearances = []
    for ax in fig.axes:
        box = ax.get_window_extent()
        for line in ax.lines:
            marker_xy = ax.transData.transform(line.get_xydata()[[0, 6, 12, 20, 27]])
            distances = np.column_stack([marker_xy[:, 0] - box.x0, box.x1 - marker_xy[:, 0], marker_xy[:, 1] - box.y0, box.y1 - marker_xy[:, 1]]) * 72 / fig.dpi
            clearance = float(distances.min() - (MARKER_SIZE + 0.35) / 2)
            assert clearance > 0, 'Curve marker intersects an axes boundary'
            marker_clearances.append(clearance)
    write_json(out / 'layout_audit_v01.json', {'texts': texts, 'overlaps': overlaps})
    assert not any((t['outside_canvas'] for t in texts)), 'Text outside canvas'
    assert not overlaps, f'Text overlap: {overlaps}'
    for ext in ['png', 'pdf']:
        with (out / f'{stem}.{ext}').open('xb') as stream:
            fig.savefig(stream, format=ext, dpi=600)
    write_json(out / 'plotted_arrays_v01.json', {'curves': curves})
    fp = FontProperties(family='DejaVu Sans', size=9.0)
    capheight = min((TextPath((0, 0), c, prop=fp).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    report = {'source_manuscript_figure': 4, 'proposed_main_text_figure': 3, 'scope': 'Style-only replot of the corrected archived summary. No selection rerun, model fitting, bootstrap or manuscript edit.', 'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], 'script_sha256': sha(__file__), 'environment': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__}, 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in [SUMMARY, SELECTED, HISTORY, STYLE]], 'size_inches': SIZE, 'png_dpi': 600, 'fonts_pt': FONTS, 'font_file': findfont(fp), 'font_file_sha256': sha(findfont(fp)), 'minimum_capital_or_numeral_height_mm': capheight, 'methods': METHODS, 'curve_linewidth_pt': WIDTH, 'marker_size_pt': MARKER_SIZE, 'band_alpha': BAND_ALPHA, 'marker_indices': [0, 6, 12, 20, 27], 'minimum_marker_edge_clearance_pt': min(marker_clearances), 'uncertainty': 'Archived sample standard deviation / sqrt(20) across independent data repeats. Mean +/- one SEM, with no clipping or recomputation.', 'summary_rows': len(summary), 'mean_values': sum((len(c['mean']) for c in curves)), 'panels': panels, 'axis_limits': 'Retain historical y limits. Logarithmic gamma and K axes. Use simpler x tick labels without modifying field values.', 'VG_sign_uncertainty': 'Zero is the historical plotting convention because VG has no conditional sign probability.', 'historical_scope_limit': 'Conditional on preserved upstream gamma_best selection. Full original four-method checkpoint arrays were not recovered in the historical correction.', 'scientific_changes': 'None. All means and SEMs are taken from the corrected archived summary.', 'text_overlaps': overlaps, 'text_outside_canvas': [], 'outputs': {ext: sha(out / f'{stem}.{ext}') for ext in ['png', 'pdf']}, 'visual_review': 'Pending separate PDF render and inspection.'}
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({'out': str(out), 'axes': len(panels), 'curves': len(curves), 'means': report['mean_values'], 'text_overlaps': overlaps}, indent=2))
if __name__ == '__main__':
    main()
