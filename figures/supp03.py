"""Restyle the archived signed-support maps without rerunning optimization.

Classification functions and colors are loaded from the archived source by AST,
without importing its solver or executing its plotting entry point. Vector cells
retain the original imshow extent and nearest-neighbor category boundaries.
Use a fresh version number. Existing files are never replaced.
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s03_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
import numpy as np
HERE = REPO_ROOT / 'data/figures/supp03'
SOURCE = REPO_ROOT / 'figures/_helpers/support_categories.py'
MANIFEST = REPO_ROOT / 'data/figures/supp03/toy_current_prior_landscapes_manifest.json'
GRID_DIR = REPO_ROOT / 'data/figures/supp03'
WIDTH, HEIGHT = (7.0, 5.9)
GAMMAS = [-20.0, -5.0, 0.0, math.log(2.0), 5.0, 10.0]
GAMMA_LABELS = ['$\\gamma=-20$', '$\\gamma=-5$', '$\\gamma=0$', '$\\gamma=\\ln 2$', '$\\gamma=5$', '$\\gamma=10$']
ROWS = [('VG', 'vg', 0.5, None), ('Exact BC', 'exact_bc', 0.5, '$\\delta=0$'), ('BC', 'bc', 0.5, '$\\delta=0$'), ('BC', 'bc', 0.9, '$\\delta=-\\ln 3$')]
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, legend=10.0, panels=11.0, groups=11.0, annotations=9.0)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def signature(a):
    a = np.ascontiguousarray(a)
    return dict(shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest())

def historical_functions():
    funcs = {'case_from_signed_support', 'classify_exact_bc', 'classify_bc_mf', 'classify_vg_mf', 'rows_to_case_grid'}
    constants = {'CASE_ORDER', 'CASE_COLORS', 'CASE_LABELS'}
    selected = []
    for node in ast.parse(SOURCE.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in funcs:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any((isinstance(t, ast.Name) and t.id in constants for t in node.targets)):
            selected.append(node)
    namespace = {'np': np, 'math': math}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    assert funcs | constants <= namespace.keys()
    return namespace

def read_grid(path):
    with gzip.open(path, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    x = np.unique([float(r['w1']) for r in rows])
    y = np.unique([float(r['w2']) for r in rows])
    assert len(rows) == len(x) * len(y) == 2601
    assert len({(r['w1'], r['w2']) for r in rows}) == 2601
    np.testing.assert_allclose(x, np.linspace(0.5, 4.5, 51), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(x, y)
    return (x, y, rows)

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def build():
    style()
    old = historical_functions()
    panels = json.loads(MANIFEST.read_text())['panels']
    order = old['CASE_ORDER']
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=150)
    arrays, records, cache = ({}, [], {})
    left, side, dx, bottom, dy = (1.0, 0.86, 1.0, 1.05, 1.2)
    for row, (name, kind, pplus, delta_label) in enumerate(ROWS):
        y0 = bottom + (3 - row) * dy
        header_y = y0 + side + 0.055
        letter = f'({chr(97 + row)})'
        fig.text(0.14 / WIDTH, header_y / HEIGHT, letter, fontsize=11.0, fontweight='bold', ha='center', va='bottom')
        fig.text(0.36 / WIDTH, header_y / HEIGHT, name, fontsize=11.0, fontweight='bold', ha='left', va='bottom')
        if delta_label:
            fig.text(1.4 / WIDTH, header_y / HEIGHT, delta_label, fontsize=9.0, ha='left', va='bottom')
        classifier = old[{'vg': 'classify_vg_mf', 'exact_bc': 'classify_exact_bc', 'bc': 'classify_bc_mf'}[kind]]
        for col, gamma in enumerate(GAMMAS):
            panel = next((p for p in panels if abs(p['gamma'] - gamma) < 1e-12 and p['pplus'] == pplus))
            path = GRID_DIR / Path(panel['csv_gz']).name
            if path not in cache:
                cache[path] = read_grid(path)
            x, y, data = cache[path]
            assert all((float(r['gamma']) == gamma and float(r['pplus']) == pplus and (float(r['beta']) == 4.0) for r in data))
            category = old['rows_to_case_grid'](data, x, y, classifier)
            assert category.shape == (51, 51) and np.isin(category, np.arange(6)).all()
            key = f'r{row + 1}_c{col + 1}'
            arrays[key] = category
            xedges = np.linspace(x[0], x[-1], len(x) + 1)
            yedges = np.linspace(y[0], y[-1], len(y) + 1)
            x0 = left + col * dx
            ax = fig.add_axes([x0 / WIDTH, y0 / HEIGHT, side / WIDTH, side / HEIGHT])
            drawn = np.full(category.shape, -1, dtype=int)
            vector_runs = []
            ax.set_facecolor(old['CASE_COLORS'][order[0]])
            for index, case in enumerate(order):
                rectangles = []
                for iy, line in enumerate(category):
                    hits = line == index
                    starts = np.flatnonzero(hits & ~np.r_[False, hits[:-1]])
                    stops = np.flatnonzero(hits & ~np.r_[hits[1:], False]) + 1
                    for start, stop in zip(starts, stops, strict=True):
                        drawn[iy, start:stop] = index
                        rectangles.append([[xedges[start], yedges[iy]], [xedges[stop], yedges[iy]], [xedges[stop], yedges[iy + 1]], [xedges[start], yedges[iy + 1]]])
                if rectangles:
                    geometry = np.asarray(rectangles, dtype=float)
                    patch = PathPatch(MplPath.make_compound_path_from_polys(geometry), facecolor=old['CASE_COLORS'][case], edgecolor='none', linewidth=0, antialiased=False, rasterized=False)
                    ax.add_patch(patch)
                    vector_runs.append(dict(category=index, rectangles=signature(geometry), color=old['CASE_COLORS'][case]))
            np.testing.assert_array_equal(drawn, category)
            ax.set_xlim(0.5, 4.5)
            ax.set_ylim(0.5, 4.5)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xticks([0.5, 3.0, 4.5], ['0.5', '3', '4.5'])
            ax.set_yticks([0.5, 3.0, 4.5], ['0.5', '3', '4.5'])
            ax.tick_params(axis='x', labelbottom=row == 3, length=2.0, pad=2.0, width=0.5)
            ax.tick_params(axis='y', labelleft=col == 0, length=2.0, pad=2.0, width=0.5)
            if row == 3:
                ax.get_xticklabels()[0].set_ha('left')
                ax.get_xticklabels()[-1].set_ha('right')
            if col == 0:
                ax.get_yticklabels()[0].set_va('bottom')
                ax.get_yticklabels()[-1].set_va('top')
                ax.set_ylabel('$w_2$', rotation=0, ha='right', va='center', labelpad=5.0, fontsize=9.5)
            if row == 0:
                fig.text((x0 + side / 2) / WIDTH, header_y / HEIGHT, GAMMA_LABELS[col], fontsize=10.0, fontweight='regular', ha='center', va='bottom')
            records.append(dict(grid_id=key, row=letter, method=kind, gamma=gamma, pplus=pplus, delta=panel['delta'], beta=panel['beta'], input=str(path), input_sha256=sha(path), classification=signature(category), vector_runs=vector_runs, category_counts=np.bincount(category.ravel(), minlength=6).tolist(), axis_box_inches=[x0, y0, side, side], limits=[0.5, 4.5, 0.5, 4.5], original_run_settings={k: panel[k] for k in ['toy_seed', 'M', 'starts', 'maxiter', 'kkt_tol', 'grid_size']}))
    arrays.update(w1=x, w2=y, xedges=xedges, yedges=yedges)
    fig.text((left + 2.5 * dx + side / 2) / WIDTH, 0.67 / HEIGHT, '$w_1$', fontsize=9.5, ha='center', va='center')
    handles = [Patch(facecolor=old['CASE_COLORS'][case], edgecolor='none', label=old['CASE_LABELS'][case]) for case in order]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 0.29 / HEIGHT), ncol=6, frameon=False, handlelength=0.8, handletextpad=0.45, columnspacing=1.0, borderaxespad=0.0)
    return (fig, arrays, records, old)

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
    archive = json.loads((REPO_ROOT / 'data/figures/supp03/manifest_v01.json').read_text())
    inputs = []
    for item in archive['copies']:
        path = REPO_ROOT / item['copy']
        assert sha(path) == item['sha256'], path
        inputs.append(dict(path=str(path), sha256=sha(path)))
    fig, arrays, panels, old = build()
    texts, overlaps = inspect_text(fig)
    assert not any((t['outside'] for t in texts)), 'Clipped text'
    assert not overlaps, f'Text overlaps {overlaps}'
    stem = f'FigureS03_PRE_style_v{args.version:02d}'
    for ext, opts in [('pdf', dict(metadata={'Title': 'Supplementary Figure S3'})), ('png', dict(dpi=600))]:
        with (out / f'{stem}.{ext}').open('xb') as f:
            fig.savefig(f, format=ext, **opts)
    with (out / 'plotted_categories_v01.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), archived_plot_source_sha256=sha(SOURCE), inputs=inputs, panels=panels, size_inches=[WIDTH, HEIGHT], png_dpi=600, pdf_fonttype=42, fonts_pt=FONTS, case_order=old['CASE_ORDER'], case_colors=old['CASE_COLORS'], case_labels=old['CASE_LABELS'], active_threshold=0.5, sign_tolerance=1e-06, classification_functions_copied_by_ast=True, extent=[0.5, 4.5, 0.5, 4.5], vector_cells=True, vector_rendering='One compound path per category built from exact horizontal cell runs', cell_edges_match_archived_imshow=True, statistical_uncertainty='No SEM or confidence intervals are plotted.', method_curve_palette='Not applicable. Colors identify signed-support categories and match the archived figure.', text_records=texts, text_overlaps=overlaps, clipped_text_count=0, environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__), numerical_optimization_executed=False, arrays_sha256=sha(out / 'plotted_categories_v01.npz'), outputs={ext: sha(out / f'{stem}.{ext}') for ext in ('pdf', 'png')}, changes=['Fixed 7.0 x 5.9 inch canvas and requested font hierarchy', 'One row letter (a) through (d), horizontal method and w2 labels', 'Column gamma headings 0.055 inches above maps, matching FigureS01', 'Exact delta=-ln(3) label replaces rounded -1.099', 'Vector cells retain the original category palette and imshow cell boundaries', '0.5 pt axes and tick strokes, 2 pt ticks and padding, no tight crop'])
    with (out / 'plot_provenance_v01.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(dict(output_directory=str(out), size_inches=[WIDTH, HEIGHT], maps=len(panels), text_overlaps=overlaps), indent=2))
    plt.close(fig)
if __name__ == '__main__':
    main()
