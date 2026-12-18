"""Restyle the saved noise-sweep means and pointwise bootstrap intervals."""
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_fig05_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/main05'
ROOT = REPO_ROOT / 'data/figures/main05'
STYLE = REPO_ROOT / 'data/figures/main05/plot_provenance_v01.json'
SIZE = [7.0, 6.9]
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'columns': 10.0, 'legend': 10.0, 'dataset': 11.0}
METHODS = [('BC', '#1f77b4', 'o'), ('VG', '#9467bd', 's')]
DELTAS = [('delta_error_VG_minus_BC', '#009E73', '$\\Delta E$'), ('delta_exact_BC_minus_VG', '#D55E00', '$\\Delta F_{1,\\mathrm{exact}}$'), ('delta_block_BC_minus_VG', '#CC79A7', '$\\Delta F_{1,\\mathrm{block}}$')]
WIDTH, MARKER_SIZE, BAND_ALPHA = (1.1, 3.6, 0.18)
SIGMAS = [0.05, 0.3, 0.6]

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

def limits(frame, quantities, bounded=False, zero=False):
    lo = min((frame[q + '_lo'].min() for q in quantities))
    hi = max((frame[q + '_hi'].max() for q in quantities))
    if zero:
        lo, hi = (min(lo, 0), max(hi, 0))
    pad = max(0.015, 0.08 * (hi - lo))
    return (max(0, lo - pad), min(1.015, hi + pad)) if bounded else (lo - pad, hi + pad)

def configure(ax):
    ax.set_axisbelow(True)
    ax.grid(color='#B8B8B8', linewidth=0.5, alpha=0.35)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.0, pad=2.0, width=0.5)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'Figure05_noise_sweep_three_sigma_v{args.version:02d}'
    manifest = json.loads((REPO_ROOT / 'data/figures/main05/manifest_v01.json').read_text())
    inputs = sorted((REPO_ROOT / 'data/figures/main05').glob('figure06_*_codex-edited_v01.csv'))
    inputs += [REPO_ROOT / 'data/figures/main05/provenance_codex-edited_v01.json', REPO_ROOT / 'data/figures/main05/verification_codex-edited_v01.json']
    for path in inputs:
        expected = next((x['sha256'] for x in manifest['copies'] if x['copy'].endswith(path.name)))
        assert sha(path) == expected, path
    reference = json.loads(STYLE.read_text())
    assert reference['fonts_pt'] == FONTS and reference['curve_linewidth_pt'] == WIDTH and (reference['marker_size_pt'] == MARKER_SIZE)
    assert all((reference['colors'][m] == color for m, color, marker in METHODS))
    exact = pd.read_csv(REPO_ROOT / 'data/figures/main05/figure06_exactK4_summary_codex-edited_v01.csv', float_precision='round_trip').sort_values('sigma')
    gamma = pd.read_csv(REPO_ROOT / 'data/figures/main05/figure06_gamma_summary_codex-edited_v01.csv', float_precision='round_trip')
    assert len(exact) == 5 and exact.n_pairs.tolist() == [20, 20, 19, 18, 20]
    assert len(gamma) == 140 and gamma.n_pairs.eq(20).all()
    assert exact.M.eq(30).all() and gamma.M.eq(30).all()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'mathtext.fontset': 'dejavusans', 'axes.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=SIZE, dpi=150)
    curves, panels, clearances = ([], [], [])

    def draw(ax, frame, xname, quantity, color, marker, panel, shade=True, sparse=False):
        x, mean, low, high = [frame[name].to_numpy() for name in [xname, quantity + '_mean', quantity + '_lo', quantity + '_hi']]
        assert np.isfinite(np.column_stack([x, mean, low, high])).all()
        assert np.all(low <= mean) and np.all(mean <= high)
        markevery = [0, 6, 12, 20, 27] if sparse else list(range(len(x)))
        band = ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA, linewidth=0.0, zorder=1) if shade else None
        line, = ax.plot(x, mean, zorder=3, markevery=markevery, **line_style(color, marker))
        assert np.array_equal(line.get_xydata(), np.column_stack([x, mean]))
        if shade:
            assert min(low) >= ax.get_ylim()[0] and max(high) <= ax.get_ylim()[1]
        curves.append({'panel': panel, 'source': 'gamma' if sparse else 'exactK4', 'sigma': float(frame.sigma.iloc[0]) if sparse else None, 'quantity': quantity, 'x': x.tolist(), 'mean': mean.tolist(), 'lower': low.tolist(), 'upper': high.tolist(), 'xy_signature': signature(line.get_xydata()), 'band_signature': signature(band.get_paths()[0].vertices) if band is not None else None, 'color': color, 'marker': marker, 'markevery': markevery, 'line_width_pt': WIDTH, 'marker_size_pt': MARKER_SIZE, 'shaded': shade, 'band_alpha': BAND_ALPHA if shade else None})

    def label(ax, letter, top):
        fig.text(ax.get_position().x0, (top + 0.12) / SIZE[1], f'({letter})', fontsize=11.0, fontweight='bold', va='center')

    def record(ax, letter, quantity, sigma=None):
        panels.append({'panel': letter, 'quantity': quantity, 'sigma': sigma, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()), 'xscale': ax.get_xscale(), 'yscale': ax.get_yscale()})
    fig.text(0.105, 6.75 / SIZE[1], 'Selected $K_{\\mathrm{hard}}=4$', fontsize=11.0, va='center')
    topgrid = fig.add_gridspec(1, 4, left=0.105, right=0.987, bottom=4.83 / SIZE[1], top=6.03 / SIZE[1], wspace=0.36)
    metrics = [('test_hard_err', 'Normalized\nRMSE', [0.2, 0.6, 1.0]), ('exact_f1', 'Exact-support\n$F_1$', [0.2, 0.5, 0.8]), ('block_f1', 'Block-level\n$F_1$', [0.7, 0.8, 0.9, 1.0])]
    for col in range(4):
        ax = fig.add_subplot(topgrid[0, col])
        configure(ax)
        ax.set_xlim(0.015, 0.635)
        ax.xaxis.set_major_locator(FixedLocator([0.05, 0.3, 0.6]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        letter = chr(97 + col)
        if col < 3:
            metric, title, ticks = metrics[col]
            lo, hi = limits(exact, ['BC_' + metric, 'VG_' + metric], bounded=metric != 'test_hard_err')
            ax.set_ylim(max(0, lo), hi)
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            for method, color, marker in METHODS:
                draw(ax, exact, 'sigma', method + '_' + metric, color, marker, letter)
            if col == 0:
                handles = [Line2D([], [], label=m, **line_style(c, k)) for m, c, k in METHODS]
                ax.legend(handles=handles, loc='upper left', frameon=False, handlelength=1.3, borderaxespad=0.35, labelspacing=0.25)
            record(ax, letter, metric)
        else:
            title = 'Paired\ndifferences'
            ax.set_ylim(*limits(exact, [d[0] for d in DELTAS], zero=True))
            ax.set_yticks([-0.4, 0, 0.4])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.axhline(0, color='#444444', linewidth=0.6, zorder=2)
            for quantity, color, name in DELTAS:
                draw(ax, exact, 'sigma', quantity, color, 'o', letter)
            record(ax, letter, 'three_paired_differences')
        label(ax, letter, 6.03)
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 6.46 / SIZE[1], title, fontsize=10.0, ha='center', va='center', linespacing=1.15)
    fig.text(0.55, 4.53 / SIZE[1], 'Response-noise standard deviation $\\sigma_\\varepsilon$', fontsize=9.5, ha='center', va='center')
    fig.text(0.105, 4.2 / SIZE[1], 'Matched reported $\\gamma$', fontsize=11.0, va='center')
    delta_handles = [Line2D([], [], label=title, **line_style(color, 'o')) for name, color, title in DELTAS]
    fig.legend(handles=delta_handles, loc='center right', bbox_to_anchor=(0.995, 4.2 / SIZE[1]), ncol=3, frameon=False, handlelength=1.1, handletextpad=0.4, columnspacing=0.85, borderaxespad=0.0)
    gamma_limits = {name: limits(gamma, [name], zero=True) for name, color, title in DELTAS}
    kmax = max(gamma.BC_K_mean.max(), gamma.VG_K_mean.max())
    for row, sigma in enumerate(SIGMAS):
        sub = gamma[np.isclose(gamma.sigma, sigma, rtol=0, atol=1e-12)].sort_values('gamma_bc_old')
        assert len(sub) == 28
        bottom = 0.47 + (len(SIGMAS) - 1 - row) * 1.1
        top = bottom + 0.82
        grid = fig.add_gridspec(1, 4, left=0.105, right=0.987, bottom=bottom / SIZE[1], top=top / SIZE[1], wspace=0.36)
        fig.text(0.016, (bottom + top) / 2 / SIZE[1], f'$\\sigma_\\varepsilon={sigma:.2f}$', fontsize=11.0, rotation=90, ha='center', va='center')
        for col in range(4):
            ax = fig.add_subplot(grid[0, col])
            configure(ax)
            letter = chr(101 + 4 * row + col)
            ax.set_xscale('log')
            ax.set_xlim(0.81, 18.25)
            ax.xaxis.set_major_locator(FixedLocator([1.0, 3.0, 10.0]))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(labelbottom=row == len(SIGMAS) - 1)
            if col == 0:
                ax.set_yscale('log')
                ax.set_ylim(0.95, max(220, kmax * 1.15))
                ax.set_yticks([1, 4, 20, 100], ['1', '4', '20', '100'])
                ax.yaxis.set_minor_locator(NullLocator())
                ax.axhline(4, color='#444444', linewidth=0.6, linestyle='--', zorder=2)
                for method, color, marker in METHODS:
                    draw(ax, sub, 'gamma_reported', method + '_K', color, marker, letter, shade=False, sparse=True)
                title = 'Realized $K_{\\mathrm{hard}}$'
                quantity = 'K'
            else:
                quantity, color, title = DELTAS[col - 1]
                ax.set_ylim(*gamma_limits[quantity])
                ax.set_yticks([-0.4, 0, 0.4] if col == 2 else [0, 0.2, 0.4])
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
                ax.axhline(0, color='#444444', linewidth=0.6, zorder=2)
                draw(ax, sub, 'gamma_reported', quantity, color, 'o', letter, sparse=True)
            label(ax, letter, top)
            if row == 0:
                box = ax.get_position()
                fig.text((box.x0 + box.x1) / 2, 3.9 / SIZE[1], title, fontsize=10.0, ha='center', va='center')
            record(ax, letter, quantity, sigma)
    fig.text(0.55, 0.13 / SIZE[1], 'Reported $\\gamma$', fontsize=9.5, ha='center', va='center')
    texts, overlaps = text_audit(fig)
    letter_axes_intersections = []
    for t in fig.findobj(Text):
        if t.get_text() in [f'({chr(97 + i)})' for i in range(16)]:
            tbox = t.get_window_extent(fig.canvas.get_renderer())
            for index, ax in enumerate(fig.axes):
                if tbox.overlaps(ax.get_window_extent()):
                    letter_axes_intersections.append([t.get_text(), index])
    assert not letter_axes_intersections, letter_axes_intersections
    write_json(out / 'layout_audit_v01.json', {'texts': texts, 'overlaps': overlaps, 'panel_letter_axes_intersections': letter_axes_intersections})
    assert not overlaps and (not any((t['outside_canvas'] for t in texts))), overlaps
    for ax in fig.axes:
        box = ax.get_window_extent()
        for line in ax.lines:
            if line.get_marker() not in ['o', 's']:
                continue
            xy = ax.transData.transform(line.get_xydata()[line.get_markevery()])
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
    history = json.loads((REPO_ROOT / 'data/figures/main05/provenance_codex-edited_v01.json').read_text())
    report = {'source_manuscript_figure': 6, 'proposed_main_text_figure': 5, 'scope': 'Style revision of archived corrected summaries. No new fits or candidate selection. Manuscript unchanged.', 'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], 'script_sha256': sha(__file__), 'environment': {'python': sys.version, 'platform': platform.platform(), 'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}, 'inputs': [{'path': str(p), 'sha256': sha(p)} for p in inputs + [STYLE]], 'size_inches': SIZE, 'png_dpi': 600, 'pdf_all_vector': True, 'fonts_pt': FONTS, 'font_file': findfont(fp), 'font_file_sha256': sha(findfont(fp)), 'minimum_capital_or_numeral_height_mm': glyph_height, 'methods': METHODS, 'delta_series': DELTAS, 'curve_linewidth_pt': WIDTH, 'marker_size_pt': MARKER_SIZE, 'band_alpha': BAND_ALPHA, 'minimum_marker_edge_clearance_pt': min(clearances), 'panels': panels, 'uncertainty': 'Archived pointwise 95% percentile whole-data-repeat bootstrap. Repeats with no eligible candidate remain missing in each resample; BC/VG and conditions share the same draws.', 'bootstrap_resamples': history['bootstrap_resamples'], 'bootstrap_seed': history['bootstrap_seeds']['figure06'], 'exactK4_pair_counts': exact.n_pairs.tolist(), 'gamma_pairs_per_condition': 20, 'displayed_gamma_sigmas': SIGMAS, 'exactK4_sigmas': exact.sigma.tolist(), 'row_selection_rationale': 'Lowest, middle and highest sampled noise levels. All five noise points retained in the top comparison. The full five-row version is preserved.', 'mean_values': sum((len(c['mean']) for c in curves)), 'displayed_confidence_limits': 2 * sum((len(c['mean']) for c in curves if c['shaded'])), 'scientific_changes': 'Display subset only. Matched-gamma rows at sigma=0.15 and 0.45 omitted from this draft; all five exact-K4 points retained. Saved values, intervals and all axis limits unchanged. Realized-K curves remain unshaded.', 'rendering_changes': 'Uniform physical typography, BC blue and VG purple, solid 1.1 pt lines and 3.6 pt markers. Sparse markers on dense gamma curves; all samples still plotted. Reduced to 16 panels by showing low, middle and high noise in matched-gamma rows. Retained historical y ranges and physical panel sizes. Three log-x tick labels replace crowded rotated labels; only bottom gamma row repeats x tick labels. Delta colors retained from the source. Gamma-panel height is 0.82 inches, leaving 0.28 inches between rows so panel letters clear adjacent axes.', 'text_overlaps': overlaps, 'text_outside_canvas': [], 'outputs': {ext: sha(out / f'{stem}.{ext}') for ext in ['png', 'pdf']}, 'visual_review': 'Pending separate PDF rendering.'}
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps({'out': str(out), 'panels': len(panels), 'curves': len(curves), 'text_overlaps': overlaps}, indent=2))
if __name__ == '__main__':
    main()
