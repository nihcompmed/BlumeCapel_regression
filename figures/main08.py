from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse, hashlib, json, os, platform, sys, tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_remaining_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator
from matplotlib.patches import Rectangle, ConnectionPatch
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main08'
ROOT = REPO_ROOT / 'data/figures/main08'
WIDTH, MARKER_SIZE, BAND_ALPHA = (1.1, 3.6, 0.18)
HEIGHT = 4.8
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'columns': 10.0, 'legend': 10.0, 'dataset': 11.0}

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

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})

def configure(ax):
    ax.set_axisbelow(True)
    ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=2.0, pad=2.0, width=0.5)

def finish(fig, out, stem, curves, report):
    texts, overlaps = text_audit(fig)
    write_json(out / 'layout_audit_v01.json', {'texts': texts, 'overlaps': overlaps})
    assert not overlaps and (not any((x['outside_canvas'] for x in texts))), overlaps
    for ext in ['png', 'pdf']:
        with (out / f'{stem}.{ext}').open('xb') as f:
            fig.savefig(f, format=ext, dpi=600)
    write_json(out / 'plotted_arrays_v01.json', {'curves': curves})
    report.update({'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], 'script_sha256': sha(__file__), 'environment': {'python': sys.version, 'platform': platform.platform(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}, 'fonts_pt': FONTS, 'png_dpi': 600, 'outputs': {ext: sha(out / f'{stem}.{ext}') for ext in ['png', 'pdf']}, 'text_overlaps': overlaps, 'text_outside_canvas': [], 'manuscript_modified': False})
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({'out': str(out), 'curves': len(curves), 'text_overlaps': overlaps}, indent=2))
METHODS = [('vg_signed', 'VG', '#9467bd', 's'), ('bc_delta_pplus0p5', 'BC, $P(+\\mid\\mathrm{active})=0.50$', '#1f77b4', 'o'), ('bc_delta_pplus0p7', 'BC, $P(+\\mid\\mathrm{active})=0.70$', '#ff7f0e', '^'), ('bc_delta_pplus0p9', 'BC, $P(+\\mid\\mathrm{active})=0.90$', '#2ca02c', 'D'), ('bc_delta_pplus0p99', 'BC, $P(+\\mid\\mathrm{active})=0.99$', '#d62728', 'v')]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', type=int, required=True)
    a = p.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'Figure08_KF49_explicit_prior_compact_v{a.version:02d}'
    summary_path = REPO_ROOT / 'data/figures/main08/normalized_rmse_summary.csv'
    folds_path = REPO_ROOT / 'data/figures/main08/selected_plot_columns_v01.csv'
    snapshot = json.loads((REPO_ROOT / 'data/figures/main08/provenance_v01.json').read_text())
    assert sha(folds_path) == snapshot['output_sha256']
    manifest = json.loads((REPO_ROOT / 'data/figures/main08/manifest_v01.json').read_text())
    assert sha(summary_path) == next((x['sha256'] for x in manifest['copies'] if x['copy'].endswith('normalized_rmse_summary.csv')))
    summary = pd.read_csv(summary_path, float_precision='round_trip')
    summary = summary[summary.analysis_label.isin([m[0] for m in METHODS])]
    assert len(summary) == 200 and summary.n_response_replicates.eq(8).all()
    style()
    fig = plt.figure(figsize=(7.0, HEIGHT), dpi=150)
    handles = [Line2D([], [], label=label, **line_style(color, marker)) for method, label, color, marker in METHODS]
    order = [0, 3, 1, 4, 2]
    fig.legend(handles=[handles[i] for i in order], loc='center', bbox_to_anchor=(0.5, 4.53 / HEIGHT), ncol=3, frameon=False, handlelength=1.3, columnspacing=1.0, handletextpad=0.4, labelspacing=0.4)
    curves = []
    panels = []
    panel_axes = []
    clipped = 0

    def draw(ax, frame, method, color, marker, panel, inset=False):
        nonlocal clipped
        d = frame[frame.analysis_label == method].sort_values('K')
        x = d.K.to_numpy()
        mean = d.mean_test_nrmse.to_numpy()
        sem = d.se_test_nrmse.to_numpy()
        line, = ax.plot(x, mean, **line_style(color, marker), zorder=3)
        band = ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=BAND_ALPHA, linewidth=0, zorder=1)
        assert np.array_equal(line.get_xydata(), np.column_stack([x, mean]))
        if inset:
            clipped += int(((mean - sem < ax.get_ylim()[0]) | (mean + sem > ax.get_ylim()[1])).sum())
        else:
            assert (mean - sem >= ax.get_ylim()[0]).all() and (mean + sem <= ax.get_ylim()[1]).all()
        curves.append({'panel': panel, 'inset': inset, 'method': method, 'target_r2': float(d.target_r2.iloc[0]), 'train_months': int(d.train_months.iloc[0]), 'x': x.tolist(), 'mean': mean.tolist(), 'sem': sem.tolist(), 'lower': (mean - sem).tolist(), 'upper': (mean + sem).tolist(), 'color': color, 'marker': marker, 'linewidth_pt': WIDTH, 'markersize_pt': MARKER_SIZE, 'band_alpha': BAND_ALPHA})
    for row, (r2, bottom, top) in enumerate([(0.7, 2.5, 4.05), (0.9, 0.55, 2.1)]):
        grid = fig.add_gridspec(1, 2, left=0.145, right=0.985, bottom=bottom / HEIGHT, top=top / HEIGHT, wspace=0.24)
        fig.text(0.018, (bottom + top) / 2 / HEIGHT, f'$R^2={r2}$', rotation=90, fontsize=11.0, va='center', ha='center')
        for col, months in enumerate([24, 36]):
            ax = fig.add_subplot(grid[0, col])
            configure(ax)
            ax.set(xlim=(0.65, 10.35), ylim=(0.7, 0.95) if row == 0 else (0.5, 0.95))
            ax.set_xticks([1, 3, 5, 7, 9, 10])
            ax.set_yticks([0.7, 0.75, 0.8, 0.85, 0.9, 0.95] if row == 0 else [0.5, 0.6, 0.7, 0.8, 0.9])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ax.axvline(5, color='#888888', linewidth=0.6, linestyle='--', zorder=0)
            letter = chr(97 + 2 * row + col)
            box = ax.get_position()
            panel_axes.append((ax, letter))
            if row == 0:
                fig.text((box.x0 + box.x1) / 2, 4.2 / HEIGHT, f'$M_{{\\mathrm{{tr}}}}={months}$', fontsize=10, ha='center', va='center')
            panel = summary[(summary.target_r2 == r2) & (summary.train_months == months)]
            for method, label, color, marker in METHODS:
                draw(ax, panel, method, color, marker, letter)
            panels.append({'panel': letter, 'r2': r2, 'months': months, 'ylim': list(ax.get_ylim())})
            if row == 1:
                ylim = (0.585, 0.665) if months == 24 else (0.54, 0.6)
                zoom = ax.inset_axes([0.62, 0.57, 0.35, 0.4])
                configure(zoom)
                zoom.set(xlim=(3.9, 6.1), ylim=ylim)
                zoom.set_xticks([4, 5, 6])
                zoom.set_yticks([0.59, 0.62, 0.65] if months == 24 else [0.54, 0.57, 0.6])
                zoom.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
                zoom.tick_params(labelsize=9.0, length=2.0, pad=2.0, width=0.5)
                for spine in zoom.spines.values():
                    spine.set_visible(True)
                    spine.set_color('#888888')
                    spine.set_linewidth(0.5)
                zoom.axvline(5, color='#888888', linewidth=0.5, linestyle='--', zorder=0)
                for method, label, color, marker in METHODS[1:]:
                    draw(zoom, panel[panel.K.between(4, 6)], method, color, marker, letter, True)
                ax.add_patch(Rectangle((3.9, ylim[0]), 2.2, ylim[1] - ylim[0], fill=False, edgecolor='#999999', linewidth=0.5, linestyle='--'))
                ax.add_artist(ConnectionPatch(xyA=(6.1, ylim[1]), xyB=(0, 0), coordsA='data', coordsB='axes fraction', axesA=ax, axesB=zoom, color='#aaaaaa', linewidth=0.5, zorder=1))
    fig.text(0.05, 2.3 / HEIGHT, 'Normalized test RMSE', rotation=90, fontsize=9.5, ha='center', va='center')
    fig.text(0.56, 0.14 / HEIGHT, 'Retained feature count $K_{\\mathrm{hard}}$', fontsize=9.5, ha='center', va='center')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_label_positions = []
    for ax, letter in panel_axes:
        tickboxes = [t.get_window_extent(renderer) for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
        right_px = min((b.x0 for b in tickboxes)) - 3.0 / 72 * fig.dpi
        x = right_px / fig.bbox.width
        y = ax.get_position().y1
        fig.text(x, y, f'({letter})', fontsize=11, fontweight='bold', ha='right', va='center')
        panel_label_positions.append({'panel': letter, 'position': [x, y], 'right_gap_from_y_tick_labels_pt': 3.0})
    finish(fig, out, stem, curves, {'source_manuscript_figure': 9, 'proposed_main_text_figure': 8, 'size_inches': [7.0, HEIGHT], 'panel_label_positions': panel_label_positions, 'main_panel_height_inches': 1.55, 'previous_exports': [], 'inputs': [{'path': str(x), 'sha256': sha(x)} for x in [summary_path, folds_path, REPO_ROOT / 'data/figures/main08/provenance_v01.json']], 'methods': METHODS, 'panels': panels, 'main_values': 200, 'inset_values': 24, 'inset_points_with_clipped_SEM': clipped, 'uncertainty': 'Mean +/- one SEM across eight response-realization means after averaging eligible windows within each realization. Methods need not have identical eligible windows.', 'changes': 'Explicit P(+|active) legend notation. Panel letters beside the upper y ticks. Compact legend and row spacing. Canvas height reduced from 5.6 to 4.8 inches while preserving panel sizes, fonts, data and axis ranges.', 'inset_note': 'Intervals crossing historical inset limits are cropped there. Full intervals remain visible in the main panels.', 'data_or_selection_changed': False})
if __name__ == '__main__':
    main()
