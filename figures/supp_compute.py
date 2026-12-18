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
HERE = REPO_ROOT / 'data/figures/supp_compute'
ROOT = REPO_ROOT / 'data/figures/supp_compute'
WIDTH, MARKER_SIZE, BAND_ALPHA = (1.1, 5.0, 0.18)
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
DATASETS = [('ames', 'Ames Housing'), ('concrete_cleanphys53', 'Concrete'), ('bike_fullX_hourK1prod_poly2', 'Bike Sharing')]

def panel_ylim(y):
    lo = min(min(y), 0.0)
    hi = max(max(y), 0.0)
    span = hi - lo
    pad = 0.12 * span if span > 1e-12 else max(abs(hi), 1.0) * 0.15
    lo -= pad
    hi += pad
    if lo < 0 < hi:
        if abs(lo) < 0.18 * hi:
            lo = -0.18 * hi
        if hi < 0.18 * abs(lo):
            hi = 0.18 * abs(lo)
    return (float(lo), float(hi))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', type=int, required=True)
    a = p.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'Figure09_compute_matched_clear_xlabel_v{a.version:02d}'
    paths = [REPO_ROOT / 'data/figures/supp_compute/equal_compute_gap_BC_vs_interpolated_VG.csv', REPO_ROOT / 'data/figures/supp_compute/timing_BC_over_VG_ratio_median.csv']
    manifest = json.loads((REPO_ROOT / 'data/figures/supp_compute/manifest_v01.json').read_text())
    for path in paths:
        assert sha(path) == next((x['sha256'] for x in manifest['copies'] if x['copy'].endswith(path.name)))
    data = pd.read_csv(paths[0], float_precision='round_trip')
    data = data[data.K_band.eq('K=1-15')]
    ratios = pd.read_csv(paths[1], float_precision='round_trip')
    style()
    fig = plt.figure(figsize=(7.0, 7.7), dpi=150)
    handles = [Line2D([], [], linestyle='none', marker='o', color='#1f77b4', markersize=MARKER_SIZE, label='BC lower error'), Line2D([], [], linestyle='none', marker='D', color='#9467bd', markersize=MARKER_SIZE, label='VG lower error'), Line2D([], [], linestyle=':', color='#999999', linewidth=0.7, label='Common-range boundary')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.55, 7.53 / 7.7), ncol=3, frameon=False, handlelength=1.2, handletextpad=0.4, columnspacing=1.0)
    curves = []
    panels = []
    for row, m in enumerate([10, 20, 30, 40, 50]):
        bottom = 0.5 + (4 - row) * 1.35
        top = bottom + 0.95
        grid = fig.add_gridspec(1, 3, left=0.14, right=0.98, bottom=bottom / 7.7, top=top / 7.7, wspace=0.42)
        fig.text(0.067, (bottom + top) / 2 / 7.7, f'$M_{{\\mathrm{{tr}}}}={m}$', fontsize=11, rotation=90, va='center', ha='center')
        for col, (dataset, title) in enumerate(DATASETS):
            ax = fig.add_subplot(grid[0, col])
            configure(ax)
            raw = data[(data.dataset == dataset) & (data.M == m)].sort_values('BC_cost_eq_VG_seeds')
            lo = max(float(raw.BC_cost_eq_VG_seeds.min()), 5.0)
            hi = min(float(raw.BC_cost_eq_VG_seeds.max()), 100.0)
            d = raw[raw.BC_cost_eq_VG_seeds.between(lo, hi)]
            x = d.BC_cost_eq_VG_seeds.to_numpy()
            y = d.gap_VG_minus_BC_mean_test.to_numpy()
            assert np.isfinite(x).all() and np.isfinite(y).all()
            ratio = ratios[(ratios.dataset == dataset) & (ratios.M == m)].iloc[0]
            np.testing.assert_allclose(x, d.BC_seed_budget.to_numpy() * ratio.BC_over_VG_path_sec, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(y, d.VG_interp_mean_test_at_same_cost.to_numpy() - d.BC_mean_test.to_numpy(), rtol=1e-12, atol=1e-12)
            ax.set(xlim=(0, 102), ylim=panel_ylim(y))
            ax.set_xticks([0, 50, 100])
            ax.tick_params(labelbottom=row == 4)
            yticks = MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(*ax.get_ylim())
            ax.yaxis.set_major_locator(FixedLocator([t for t in yticks if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3g'))
            ax.axhline(0, color='#777777', linewidth=0.6, linestyle='--', zorder=0)
            for boundary in [lo, hi]:
                ax.axvline(boundary, color='#999999', linewidth=0.65, linestyle=':', zorder=1)
            line, = ax.plot(x, y, color='#333333', linewidth=WIDTH, zorder=2)
            pos = y >= 0
            ax.plot(x[pos], y[pos], linestyle='none', color='#1f77b4', marker='o', markersize=MARKER_SIZE, markeredgewidth=0.35, markeredgecolor='white', zorder=3)
            ax.plot(x[~pos], y[~pos], linestyle='none', color='#9467bd', marker='D', markersize=MARKER_SIZE, markeredgewidth=0.35, markeredgecolor='white', zorder=3)
            letter = chr(97 + row * 3 + col)
            box = ax.get_position()
            fig.text(box.x0, (top + 0.13) / 7.7, f'({letter})', fontsize=11, fontweight='bold', va='center')
            if row == 0:
                fig.text((box.x0 + box.x1) / 2, 7.23 / 7.7, title, fontsize=10, ha='center', va='center')
            curves.append({'panel': letter, 'dataset': dataset, 'M': m, 'x': x.tolist(), 'gap': y.tolist(), 'BC_seed_budget': d.BC_seed_budget.tolist(), 'BC_mean_test': d.BC_mean_test.tolist(), 'VG_interp_mean_test_at_same_cost': d.VG_interp_mean_test_at_same_cost.tolist(), 'common_range': [lo, hi], 'ratio': float(ratio.BC_over_VG_path_sec), 'BC_lower_indices': np.flatnonzero(pos).tolist(), 'VG_lower_indices': np.flatnonzero(~pos).tolist()})
            panels.append({'panel': letter, 'dataset': dataset, 'M': m, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim())})
    fig.text(0.018, 0.49, 'Mean error difference $G(C)$', fontsize=9.5, rotation=90, ha='center', va='center')
    fig.text(0.56, 0.14 / 7.7, 'Compute budget $C$ (equivalent VG initializations)', fontsize=9.5, ha='center', va='center')
    finish(fig, out, stem, curves, {'source_manuscript_figure': 10, 'proposed_main_text_figure': 9, 'size_inches': [7.0, 7.7], 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in paths], 'panels': panels, 'points': sum((len(c['x']) for c in curves)), 'uncertainty': 'None provided in this archived aggregate comparison. No uncertainty has been invented.', 'changes': 'Transpose to three dataset columns and five training-size rows for legible fonts. BC-favorable points blue circles, VG-favorable points purple diamonds. Replace hatch fills with dotted common-range boundaries. Add lower-case panel letters and shared axis labels. Preserve all source comparison coordinates and panel y ranges; extend x display to 102 for marker clearance.', 'markersize_pt': MARKER_SIZE, 'previous_markersize_pt': 5.0, 'xlabel': 'Compute budget C (equivalent VG initializations)', 'revision': 'Clarify the shared compute coordinate in the x-axis label. All data, geometry and other styling including 5.0 pt markers retained from replot_larger_markers_v03.', 'data_or_selection_changed': False, 'compute_scope': 'Archived approximate retrospective timing normalization and interpolated VG comparison. No new wall-clock experiments.'})
if __name__ == '__main__':
    main()
