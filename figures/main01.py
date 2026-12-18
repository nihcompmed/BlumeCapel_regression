"""K=4 Figure01 with method markers and translucent mean +/- SEM bands.

Uses the archived method-specific mean and SEM summaries. No fitting,
selection, repeat matching, or reaggregation. Refuses to overwrite exports.
"""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import _main01_style as style
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main01'
METHODS = style.METHODS
M_VALUES = style.M_VALUES
COLORS = style.COLORS
LABELS = style.LABELS
FONTS = style.FONTS
METRICS = [('exact_recall', 'Exact-support F1'), ('block_f1', 'Block-level F1'), ('test_err', 'Normalized RMSE')]
LIMITS = {'A1b': {'exact_recall': [-0.02, 1.03], 'block_f1': [0.45, 1.03], 'test_err': [0.1, 1.03]}, 'A2': {'exact_recall': [-0.02, 0.5], 'block_f1': [0.45, 1.03], 'test_err': [0.4, 1.03]}}
TICKS = {'A1b': {'exact_recall': [0.0, 0.25, 0.5, 0.75, 1.0], 'block_f1': [0.5, 0.75, 1.0], 'test_err': [0.2, 0.4, 0.6, 0.8, 1.0]}, 'A2': {'exact_recall': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 'block_f1': [0.5, 0.75, 1.0], 'test_err': [0.4, 0.6, 0.8, 1.0]}}
MARKERS = {'BC': 'o', 'VG': 's', 'Lasso': '^', 'MCP': 'D', 'SCAD': 'v'}
MARKER_SIZE = 3.6
CURVE_WIDTH = 1.1
BAND_ALPHA = 0.18
FIGURE_HEIGHT = 4.55
ORIGINAL_HEIGHT = 5.0
VERTICAL_SCALE = ORIGINAL_HEIGHT / FIGURE_HEIGHT

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'Figure01_K4_lower_legend_compact_v{args.version:02d}'
    assert sha(style.SUMMARY) == style.SUMMARY_SHA
    summary = pd.read_csv(style.SUMMARY)
    selected = summary[summary.displayed & summary.K.eq(4)].copy()
    assert len(selected) == 50
    assert not selected.duplicated(['dataset', 'method', 'M']).any()
    assert selected.n.gt(1).all()
    for stat in ['mean', 'sem']:
        np.testing.assert_array_equal(selected['exact_recall_' + stat], selected['exact_precision_' + stat])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FONTS['ticks'], 'axes.labelsize': FONTS['axis_labels'], 'axes.titlesize': FONTS['columns'], 'xtick.labelsize': FONTS['ticks'], 'ytick.labelsize': FONTS['ticks'], 'legend.fontsize': FONTS['legend'], 'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(7.0, FIGURE_HEIGHT), dpi=150)
    curves, panels = ([], [])
    for row, (dataset, label, top, bottom, heading_y) in enumerate([('A1b', 'Dataset A1', 0.79, 0.535, 0.875), ('A2', 'Dataset A2', 0.355, 0.1, 0.44)]):
        top, bottom, heading_y = [v * VERTICAL_SCALE for v in (top, bottom, heading_y)]
        gs = fig.add_gridspec(1, 3, left=0.085, right=0.983, top=top, bottom=bottom, wspace=0.34)
        fig.text(0.025, heading_y, label, fontsize=FONTS['dataset'], fontweight='bold', va='center', ha='left')
        for column, (metric, title) in enumerate(METRICS):
            ax = fig.add_subplot(gs[0, column])
            limits = LIMITS[dataset][metric]
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#B8B8B8', alpha=0.35, linewidth=0.5)
            for method in METHODS:
                data = selected[selected.dataset.eq(dataset) & selected.method.eq(method)].set_index('M').reindex(M_VALUES)
                mean = data[metric + '_mean'].to_numpy(float)
                sem = data[metric + '_sem'].to_numpy(float)
                assert np.isfinite(mean).all() and np.isfinite(sem).all()
                assert ((mean - sem >= limits[0]) & (mean + sem <= limits[1])).all()
                band = ax.fill_between(M_VALUES, mean - sem, mean + sem, color=COLORS[method], alpha=BAND_ALPHA, edgecolor='none', linewidth=0.0, zorder=1)
                line, = ax.plot(M_VALUES, mean, color=COLORS[method], linestyle='-', marker=MARKERS[method], markersize=MARKER_SIZE, linewidth=CURVE_WIDTH, markeredgewidth=0.35, markeredgecolor='white', zorder=3)
                np.testing.assert_array_equal(line.get_xdata(), M_VALUES)
                np.testing.assert_array_equal(line.get_ydata(), mean)
                curves.append({'dataset': dataset, 'method': method, 'metric': metric, 'K': 4, 'M': list(M_VALUES), 'n': data.n.astype(int).tolist(), 'mean': line.get_ydata().tolist(), 'sem': sem.tolist(), 'linestyle': line.get_linestyle(), 'marker': line.get_marker(), 'marker_size_pt': line.get_markersize(), 'marker_edge_width_pt': line.get_markeredgewidth(), 'marker_edge_color': line.get_markeredgecolor(), 'line_width_pt': line.get_linewidth(), 'band_alpha': band.get_alpha(), 'band_facecolors_rgba': band.get_facecolors().tolist(), 'band_linewidth_pt': band.get_linewidths().tolist(), 'band_zorder': band.get_zorder(), 'line_zorder': line.get_zorder(), 'band_paths': [p.vertices.tolist() for p in band.get_paths()]})
            ax.set_xlim(8.0, 52.0)
            ax.set_ylim(*limits)
            ax.xaxis.set_major_locator(FixedLocator(M_VALUES))
            ax.yaxis.set_major_locator(FixedLocator(TICKS[dataset][metric]))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f' if metric == 'test_err' else '%.2f'))
            ax.tick_params(axis='both', length=2.0, pad=2.0)
            ax.set_title(title, pad=8.0)
            box = ax.get_position()
            letter = chr(ord('a') + 3 * row + column)
            fig.text(box.x0 - 0.018, box.y1 + 0.027 * VERTICAL_SCALE, f'({letter})', fontsize=FONTS['dataset'], fontweight='bold', va='center', ha='left')
            panels.append({'dataset': dataset, 'metric': metric, 'label': letter, 'title': ax.get_title(), 'ylim': list(ax.get_ylim()), 'xlim': list(ax.get_xlim()), 'bounds_figure': list(box.bounds)})
    fig.text(0.54, 0.025 * VERTICAL_SCALE, 'Training size $M_{\\mathrm{tr}}$', fontsize=FONTS['axis_labels'], ha='center', va='center')
    handles = [Line2D([], [], color=COLORS[m], linestyle='-', marker=MARKERS[m], markersize=MARKER_SIZE, markeredgewidth=0.35, markeredgecolor='white', linewidth=CURVE_WIDTH, label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.54, 0.875 * VERTICAL_SCALE), ncol=5, frameon=False, handlelength=2.0, handletextpad=0.45, columnspacing=1.25, borderaxespad=0.0)
    text, overlaps = style.inspect_text(fig)
    assert not any((t['outside_canvas'] for t in text)), 'Text outside canvas'
    assert not overlaps, f'Text overlap {overlaps}'
    for ext, opts in [('pdf', {'metadata': {'Title': 'A1 and A2 at K=4', 'Subject': 'Method-specific archived means and SEMs across training sizes'}}), ('png', {'dpi': 600})]:
        with (out / f'{stem}.{ext}').open('xb') as stream:
            fig.savefig(stream, format=ext, **opts)
    style.write_json(out / 'plotted_curves_v01.json', curves)
    with (out / 'selected_K4_summary_v01.csv').open('x') as stream:
        selected.to_csv(stream, index=False)
    fp = FontProperties(family='DejaVu Sans', size=min(FONTS.values()))
    glyph_height = min((TextPath((0, 0), c, prop=fp).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    report = {'scope': 'Compact legend-layout revision of the finalized six-panel K=4 figure. Earlier exports and manuscript unchanged.', 'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], 'script_sha256': sha(__file__), 'versioned_style_dependency': {'path': str(Path(style.__file__).resolve()), 'sha256': sha(style.__file__)}, 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in [style.SUMMARY, style.PROVENANCE]], 'environment': {'python': sys.version, 'platform': platform.platform(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}, 'fixed_realized_K': 4, 'training_sizes': M_VALUES, 'axes_count': 6, 'curve_count': 30, 'size_inches': [7.0, FIGURE_HEIGHT], 'size_mm': [177.8, FIGURE_HEIGHT * 25.4], 'layout_revision': 'Legend aligned with the Dataset A1 header. Canvas top margin reduced by 0.45 inches. Physical positions and sizes of all six panels preserved.', 'legend_center_inches': [7.0 * 0.54, 5.0 * 0.875], 'previous_canvas_height_inches': ORIGINAL_HEIGHT, 'png_dpi': 600, 'fonts_pt': FONTS, 'font_file': findfont(fp), 'font_file_sha256': sha(findfont(fp)), 'minimum_capital_or_numeral_height_mm': glyph_height, 'colors': COLORS, 'method_linestyle': 'solid', 'markers': MARKERS, 'marker_size_pt': MARKER_SIZE, 'marker_edge_width_pt': 0.35, 'marker_edge_color': 'white', 'curve_linewidth_pt': CURVE_WIDTH, 'uncertainty_style': 'shaded SEM bands', 'band_alpha': BAND_ALPHA, 'band_edge': 'none', 'band_interpolation': 'piecewise linear', 'axis_limits': LIMITS, 'panels': panels, 'main_text_items': text, 'text_overlaps': overlaps, 'text_outside_canvas': [], 'exact_support_F1': 'The archived exact_recall values are plotted as exact-support F1. With true and selected support size both four, exact recall, precision and F1 all equal TP/4 within every fitted model, including zero when TP=0. Recall and precision means and SEMs are identical in all 50 source rows. This is not the fraction of repeats with completely correct support.', 'uncertainty': "Shading spans archived mean +/- one SEM across each method's eligible repeats. Band boundaries connect the sampled training sizes with straight segments. No smoothing, confidence-interval conversion or restriction to common paired repeats.", 'selection': 'Original validation-selected exact-K candidates, unchanged.', 'randomness': 'None. No fitting, bootstrap, selection or averaging rerun.', 'insertion': 'Insert at 177.8 mm width to preserve the designed typography.', 'accessibility_note': 'Method identity is encoded by distinct marker shapes as well as color. All connecting lines remain solid. Coincident data may still overlap.', 'outputs': {ext: sha(out / f'{stem}.{ext}') for ext in ['pdf', 'png']}, 'visual_review': 'Pending PDF render inspection.'}
    style.write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ['size_inches', 'axes_count', 'curve_count', 'text_overlaps']}, indent=2))
    print(out)
if __name__ == '__main__':
    main()
