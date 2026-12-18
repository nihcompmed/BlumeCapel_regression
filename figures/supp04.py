"""Restyle S04 from archived objective slices without running optimization.

The exact, aligned VG, and seven BC curves retain their 51 sampled values.
The second panel subtracts each displayed curve's own sampled minimum.
The plotting-source read_slice function is loaded by AST without executing
its original entry point. Use an unused version number to preserve exports.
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
import math
import os
import platform
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s04_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
HERE = REPO_ROOT / 'data/figures/supp04'
SOURCE = REPO_ROOT / 'figures/_helpers/objective_slices.py'
MANIFEST = REPO_ROOT / 'data/figures/supp04/toy_current_prior_landscapes_manifest.json'
PRIOR = REPO_ROOT / 'data/figures/supp04/fig_toy_current_prior_slice_overlay_gln2_w2_0p98_manifest.json'
WIDTH, HEIGHT = (7.0, 3.8)
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, legend=10.0, panels=11.0, groups=11.0, annotations=9.0)
COLORS = dict(Exact='#e69f00', VG='#c77dff', BC='#1f77b4')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def signature(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=float))
    return dict(shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())

def historical_reader():
    selected = [n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'read_slice']
    assert len(selected) == 1
    namespace = dict(Path=Path, csv=csv, gzip=gzip, math=math, np=np)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['read_slice']

def load_curves():
    manifest = json.loads(MANIFEST.read_text())
    prior = json.loads(PRIOR.read_text())
    gamma = math.log(2.0)
    pplus_values = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    assert prior['gamma'] == gamma and prior['w2_observed'] == 0.98 and (prior['pplus_values'] == pplus_values)
    selected = {p['pplus']: p for p in manifest['panels'] if abs(p['gamma'] - gamma) < 1e-12}
    assert sorted(selected) == pplus_values
    paths = {}
    for pplus, panel in selected.items():
        paths[pplus] = next((REPO_ROOT / 'data/figures/supp04').glob(Path(panel['csv_gz']).name))
    read_slice = historical_reader()
    specs = [dict(key='exact', method='Exact', pplus=0.5, column='exact_bc_nll', label='Exact BC ($\\delta=0$)', color=COLORS['Exact'], linewidth=2.4, linestyle='-'), dict(key='vg', method='VG', pplus=0.5, column='vg_mf_aligned_value', label='VG', color=COLORS['VG'], linewidth=0.9, linestyle=(0, (6, 3)))]
    prior_colors = plt.get_cmap('viridis')(np.linspace(0.08, 0.9, 7))
    for index, pplus in enumerate(pplus_values):
        panel = selected[pplus]
        neutral = pplus == 0.5
        delta = '0' if neutral else f"{panel['delta']:.3f}"
        specs.append(dict(key=f"bc_{str(pplus).replace('.', 'p')}", method='BC', pplus=pplus, column='bc_mf_value', label=f'BC $\\delta={delta}$', color=COLORS['BC'] if neutral else list(prior_colors[index]), linewidth=1.5 if neutral else 0.9, linestyle='-'))
    arrays = {}
    records = []
    for spec in specs:
        path = paths[spec['pplus']]
        x, y, w2 = read_slice(path, spec['column'], 0.98)
        assert len(x) == len(y) == 51 and w2 == 0.98 and np.isfinite(y).all()
        np.testing.assert_allclose(x, np.linspace(0.5, 4.5, 51), rtol=0, atol=1e-14)
        minimum = float(y.min())
        centered = y - minimum
        arrays[spec['key'] + '_x'] = x
        arrays[spec['key'] + '_full'] = y
        arrays[spec['key'] + '_centered'] = centered
        panel = selected[spec['pplus']]
        records.append(dict(**spec, gamma=gamma, delta=panel['delta'], w2=w2, beta=panel['beta'], input=str(path), input_sha256=sha(path), sampled_minimum=minimum, x=signature(x), full=signature(y), centered=signature(centered), original_run_settings={k: panel[k] for k in ['toy_seed', 'M', 'starts', 'maxiter', 'kkt_tol', 'grid_size']}))
    return (arrays, records)

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def build(arrays, records):
    style()
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=150)
    boxes = [[0.6, 1.2, 2.8, 2.3], [4.0, 1.2, 2.8, 2.3]]
    axes = [fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT]) for x, y, w, h in boxes]
    drawing_order = ['exact'] + [r['key'] for r in records if r['method'] == 'BC' and r['pplus'] != 0.5] + ['bc_0p5', 'vg']
    lookup = {r['key']: r for r in records}
    lines = []
    for panel, ax, representation in zip('ab', axes, ['full', 'centered']):
        for key in drawing_order:
            spec = lookup[key]
            line, = ax.plot(arrays[key + '_x'], arrays[key + '_' + representation], color=spec['color'], linewidth=spec['linewidth'], linestyle=spec['linestyle'], marker=None, solid_capstyle='butt', dash_capstyle='butt')
            lines.append(dict(panel=panel, key=key, representation=representation, x=signature(line.get_xdata()), y=signature(line.get_ydata()), color_hex=to_hex(line.get_color()), linewidth_pt=line.get_linewidth(), linestyle=line.get_linestyle(), marker=line.get_marker()))
        ax.set_xlim(0.5, 4.5)
        ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5])
        ax.get_xticklabels()[0].set_ha('left')
        ax.get_xticklabels()[-1].set_ha('right')
        ax.set_xlabel('$w_1$', labelpad=4.0)
        ax.tick_params(length=2.0, pad=2.0, width=0.5)
        ax.grid(True, color='0.90', linewidth=0.5)
        ax.set_axisbelow(True)
    global_min = min((r['sampled_minimum'] for r in records))
    axes[0].set_ylim(global_min - 0.5, global_min + 25.0)
    axes[0].set_yticks([25.0, 30.0, 35.0, 40.0, 45.0])
    axes[1].set_ylim(-0.1, 25.0)
    axes[1].set_yticks([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    axes[0].set_ylabel('$F$', rotation=0, ha='right', va='center', labelpad=7.0)
    axes[1].set_ylabel('$\\Delta F$', rotation=0, ha='right', va='center', labelpad=7.0)
    for letter, title, x in [('a', 'Full objective', 0.6), ('b', 'Minimum subtracted', 4.0)]:
        fig.text(x / WIDTH, 3.58 / HEIGHT, f'({letter})', fontsize=11.0, fontweight='bold', ha='left', va='bottom')
        fig.text((x + 0.32) / WIDTH, 3.58 / HEIGHT, title, fontsize=10.0, fontweight='regular', ha='left', va='bottom')
    handles = [Line2D([], [], color=r['color'], linewidth=r['linewidth'], linestyle=r['linestyle'], label=r['label']) for r in records]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.52, 0.36 / HEIGHT), ncol=3, frameon=False, handlelength=2.0, handletextpad=0.65, columnspacing=1.6, labelspacing=0.45, borderaxespad=0.0)
    axes_records = [dict(panel=letter, box_inches=box, xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim())) for letter, box, ax in zip('ab', boxes, axes)]
    return (fig, lines, axes_records)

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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    archive = json.loads((REPO_ROOT / 'data/figures/supp04/manifest_v01.json').read_text())
    inputs = []
    for item in archive['copies']:
        path = REPO_ROOT / item['copy']
        assert sha(path) == item['sha256']
        inputs.append(dict(path=str(path), sha256=sha(path)))
    arrays, records = load_curves()
    fig, lines, axes = build(arrays, records)
    texts, overlaps = inspect_text(fig)
    assert not any((t['outside'] for t in texts)), 'Clipped text'
    assert not overlaps, f'Text overlaps {overlaps}'
    stem = f'FigureS04_PRE_style_v{args.version:02d}'
    for ext, opts in [('pdf', dict(metadata={'Title': 'Supplementary Figure S4'})), ('png', dict(dpi=600))]:
        with (out / f'{stem}.{ext}').open('xb') as f:
            fig.savefig(f, format=ext, **opts)
    with (out / 'plotted_values_v01.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), inputs=inputs, curves=records, lines=lines, axes=axes, size_inches=[WIDTH, HEIGHT], png_dpi=600, pdf_fonttype=42, fonts_pt=FONTS, method_colors=COLORS, parameters_in_caption_only=True, normalization='Stored full objectives, including aligned VG. Each centered curve subtracts its own sampled minimum.', statistical_uncertainty='No SEM or confidence intervals are plotted.', axes_and_ticks_width_pt=0.5, tick_length_pt=2.0, tick_padding_pt=2.0, text_records=texts, text_overlaps=overlaps, clipped_text_count=0, arrays_sha256=sha(out / 'plotted_values_v01.npz'), outputs={ext: sha(out / f'{stem}.{ext}') for ext in ('pdf', 'png')}, numerical_optimization_executed=False, environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__), changes=['Fixed 7.0 x 3.8 inch canvas, final-size PRE font hierarchy', 'Panels (a) and (b), horizontal F and Delta F labels with definitions in caption', 'Exact gold, neutral BC blue, VG bright purple dashed, other BC priors retain viridis colors', 'Layered reference widths 2.4/1.5/0.9 pt; other BC prior curves 0.9 pt, without markers', 'Readable shared nine-entry legend; no tight bounding-box export'])
    with (out / 'plot_provenance_v01.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(output_directory=str(out), curves=len(records), size_inches=[WIDTH, HEIGHT], text_overlaps=overlaps), indent=2))
    plt.close(fig)
if __name__ == '__main__':
    main()
