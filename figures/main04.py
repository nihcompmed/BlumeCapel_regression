"""Restyle the archived correlation sweep without changing means or confidence intervals."""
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_fig04_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main04'
ROOT = REPO_ROOT / 'data/figures/main04'
SUMMARY = REPO_ROOT / 'data/figures/main04/figure05_summary_codex-edited_v01.csv'
PAIRED = REPO_ROOT / 'data/figures/main04/figure05_paired_repeats_codex-edited_v01.csv'
SELECTED = REPO_ROOT / 'data/figures/main04/figure05_selected_records_codex-edited_v01.csv'
COVERAGE = REPO_ROOT / 'data/figures/main04/figure05_coverage_codex-edited_v01.csv'
HISTORY = REPO_ROOT / 'data/figures/main04/provenance_codex-edited_v01.json'
STYLE = REPO_ROOT / 'data/figures/main04/plot_provenance_v01.json'
SIZE = [7.0, 4.75]
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'columns': 10.0, 'legend': 10.0, 'dataset': 11.0}
METHODS = [('BC', '#1f77b4', 'o'), ('VG', '#9467bd', 's')]
METRICS = [('test_hard_err', 'Normalized RMSE'), ('exact_f1', 'Exact-support $F_1$'), ('block_f1', 'Block-level $F_1$')]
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
    stem = f'Figure04_correlation_sweep_inside_legend_ymin085_v{args.version:02d}'
    manifest = json.loads((REPO_ROOT / 'data/figures/main04/manifest_v01.json').read_text())
    for path in [SUMMARY, PAIRED, SELECTED, COVERAGE, HISTORY]:
        expected = next((x['sha256'] for x in manifest['copies'] if x['copy'].endswith(path.name)))
        assert sha(path) == expected
    reference = json.loads(STYLE.read_text())
    assert reference['fonts_pt'] == FONTS
    assert reference['curve_linewidth_pt'] == WIDTH and reference['marker_size_pt'] == MARKER_SIZE
    assert all((reference['colors'][m] == color for m, color, _ in METHODS))
    summary = pd.read_csv(SUMMARY, float_precision='round_trip')
    assert len(summary) == 14 and summary.n_pairs.eq(20).all() and summary.M.eq(40).all()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=SIZE, dpi=150)
    handles = [Line2D([], [], label=method, **line_style(color, marker)) for method, color, marker in METHODS]
    curves, panels, clearances = ([], [], [])
    for row, (sigma, bottom, top) in enumerate([(0.15, 2.71, 4.21), (0.45, 0.58, 2.08)]):
        sub = summary[np.isclose(summary.sigma, sigma, rtol=0, atol=1e-12)].sort_values('rho_within')
        assert len(sub) == 7
        grid = fig.add_gridspec(1, 3, left=0.1, right=0.985, bottom=bottom / SIZE[1], top=top / SIZE[1], wspace=0.34)
        fig.text(0.025, (bottom + top) / 2 / SIZE[1], f'$\\sigma_\\varepsilon={sigma:.2f}$', rotation=90, fontsize=11.0, va='center', ha='center')
        for col, (metric, title) in enumerate(METRICS):
            ax = fig.add_subplot(grid[0, col])
            ax.set_axisbelow(True)
            ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
            for side in ['top', 'right']:
                ax.spines[side].set_visible(False)
            ax.tick_params(length=2.0, pad=2.0, width=0.5)
            if col == 0:
                lo = min((sub[m + '_' + metric + '_lo'].min() for m, _, _ in METHODS))
                hi = max((sub[m + '_' + metric + '_hi'].max() for m, _, _ in METHODS))
                pad = max(0.015, 0.08 * (hi - lo))
                limits = (max(0.0, lo - pad), hi + pad)
                ticks = [0.1, 0.15, 0.2] if row == 0 else [0.3, 0.35, 0.4, 0.45]
            elif col == 1:
                limits, ticks = ((0.0, 1.02), [0.0, 0.25, 0.5, 0.75, 1.0])
            else:
                limits, ticks = ((0.85, 1.015), [0.85, 0.9, 0.95, 1.0])
            ax.set(xlim=(0.065, 0.985), ylim=limits)
            ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 0.5, 0.7, 0.9]))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            for method, color, marker in METHODS:
                quantity = method + '_' + metric
                x, mean, low, high = [sub[name].to_numpy() for name in ['rho_within', quantity + '_mean', quantity + '_lo', quantity + '_hi']]
                assert np.isfinite(np.column_stack([x, mean, low, high])).all()
                assert (low <= mean).all() and (mean <= high).all()
                assert min(low) >= limits[0] and max(high) <= limits[1]
                band = ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA, linewidth=0.0, zorder=1)
                line, = ax.plot(x, mean, zorder=3, **line_style(color, marker))
                assert np.array_equal(line.get_xydata(), np.column_stack([x, mean]))
                curves.append({'sigma': sigma, 'method': method, 'metric': metric, 'x': x.tolist(), 'mean': mean.tolist(), 'lower': low.tolist(), 'upper': high.tolist(), 'xy_signature': signature(line.get_xydata()), 'band_signature': signature(band.get_paths()[0].vertices), 'color': color, 'marker': marker, 'line_width_pt': WIDTH, 'marker_size_pt': MARKER_SIZE, 'band_alpha': BAND_ALPHA})
            if row == 0 and col == 0:
                ax.legend(handles=handles, loc='upper left', ncol=1, frameon=False, handlelength=1.8, borderaxespad=0.6, labelspacing=0.4)
            box = ax.get_position()
            fig.text(box.x0, (top + 0.13) / SIZE[1], f'({chr(97 + row * 3 + col)})', fontsize=11.0, fontweight='bold', va='center')
            if row == 0:
                fig.text((box.x0 + box.x1) / 2, 4.61 / SIZE[1], title, fontsize=10.0, ha='center', va='center')
            panels.append({'sigma': sigma, 'metric': metric, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim())})
    fig.text(0.54, 0.16 / SIZE[1], 'Within-block correlation $\\rho_{\\mathrm{within}}$', fontsize=9.5, ha='center', va='center')
    texts, overlaps = text_audit(fig)
    legend_ax = fig.axes[0]
    legend_box = legend_ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    axis_box = legend_ax.get_window_extent()
    assert axis_box.contains(legend_box.x0, legend_box.y0) and axis_box.contains(legend_box.x1, legend_box.y1)
    legend_intersections = []
    for artist in [*legend_ax.lines, *legend_ax.collections]:
        paths = artist.get_paths() if hasattr(artist, 'get_paths') else [artist.get_path()]
        for path in paths:
            if artist.get_transform().transform_path(path).intersects_bbox(legend_box, filled=artist in legend_ax.collections):
                legend_intersections.append(type(artist).__name__)
    assert not legend_intersections, 'Legend covers a curve or interval'
    write_json(out / 'layout_audit_v01.json', {'texts': texts, 'overlaps': overlaps, 'legend_panel': 'a', 'legend_inside_axes': True, 'legend_bounds_px': list(legend_box.extents), 'legend_curve_or_band_intersections': legend_intersections})
    assert not overlaps and (not any((t['outside_canvas'] for t in texts)))
    for ax in fig.axes:
        box = ax.get_window_extent()
        for line in ax.lines:
            xy = ax.transData.transform(line.get_xydata())
            distance = np.column_stack([xy[:, 0] - box.x0, box.x1 - xy[:, 0], xy[:, 1] - box.y0, box.y1 - xy[:, 1]]) * 72 / fig.dpi
            clearance = float(distance.min() - (MARKER_SIZE + 0.35) / 2)
            assert clearance > 0, 'Marker intersects axes boundary'
            clearances.append(clearance)
    for ext in ['png', 'pdf']:
        with (out / f'{stem}.{ext}').open('xb') as stream:
            fig.savefig(stream, format=ext, dpi=600)
    write_json(out / 'plotted_arrays_v01.json', {'curves': curves})
    fp = FontProperties(family='DejaVu Sans', size=9.0)
    glyph_height = min((TextPath((0, 0), c, prop=fp).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    history = json.loads(HISTORY.read_text())
    report = {'source_manuscript_figure': 5, 'proposed_main_text_figure': 4, 'scope': 'Style revision of the archived means and confidence intervals. No new candidate selection or fitting. Manuscript unchanged.', 'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], 'script_sha256': sha(__file__), 'environment': {'python': sys.version, 'platform': platform.platform(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}, 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in [SUMMARY, PAIRED, SELECTED, COVERAGE, HISTORY, STYLE]], 'size_inches': SIZE, 'png_dpi': 600, 'pdf_all_vector': True, 'fonts_pt': FONTS, 'font_file': findfont(fp), 'font_file_sha256': sha(findfont(fp)), 'minimum_capital_or_numeral_height_mm': glyph_height, 'methods': METHODS, 'curve_linewidth_pt': WIDTH, 'marker_size_pt': MARKER_SIZE, 'band_alpha': BAND_ALPHA, 'minimum_marker_edge_clearance_pt': min(clearances), 'panels': panels, 'uncertainty': 'Archived pointwise 95% percentile bootstrap intervals over whole data-repeat IDs, shared across methods and conditions. These are not SEM or simultaneous confidence bands.', 'bootstrap_resamples': history['bootstrap_resamples'], 'bootstrap_seed': history['bootstrap_seeds']['figure05'], 'n_paired_repeats': 20, 'rho_values': [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95], 'mean_values': 84, 'confidence_limits': 168, 'scientific_changes': 'None. All plotted values copied from the corrected archived summary.', 'rendering_changes': 'Uniform typography, BC blue circles and VG purple squares, 1.1 pt solid lines, alpha 0.18 bands, six panel letters, simpler horizontal ticks, shared column headings and x label. Legend moved inside panel (a), upper left. Both block-level F1 panels now start at 0.85. Empty external legend space removed from canvas height; physical panel sizes and font sizes retained. Other axis ranges retained.', 'text_overlaps': overlaps, 'text_outside_canvas': [], 'outputs': {ext: sha(out / f'{stem}.{ext}') for ext in ['png', 'pdf']}, 'visual_review': 'Pending separate PDF rendering.'}
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({'out': str(out), 'panels': len(panels), 'curves': len(curves), 'text_overlaps': overlaps}, indent=2))
if __name__ == '__main__':
    main()
