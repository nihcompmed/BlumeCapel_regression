"""Restyle supplementary S1 from archived grids at its final physical size.

No fitting, sampling, or new numerical result. All 18 contour geometries,
colors, levels, and limits must match the archived manuscript audit. Only
layout, typography, annotations, and contour/axis stroke widths change.
Revision v05 moves gamma headings down to the row-header level, 0.055 inches
above the top plot edges. Horizontal method and w2 labels are retained.
Run with a fresh --version. Previous sources and exports are never replaced.
"""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s01_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.text import Text
from matplotlib.textpath import TextPath
import numpy as np
HERE = REPO_ROOT / 'data/figures/supp01'
INPUT = REPO_ROOT / 'data/figures/supp01'
PRIOR_AUDIT = REPO_ROOT / 'data/figures/supp01/Figure01_Two_feature_objective_landscapes_fonts_matched_Figure11_v01_audit.json'
COLLECTION = REPO_ROOT / 'data/figures/supp01/manifest_v01.json'
ROWS = [('VG', 'vg_mf_aligned_value'), ('Exact BC', 'exact_bc_nll'), ('BC', 'bc_mf_value')]
GAMMAS = [-20.0, -5.0, 0.0, float(np.log(2.0)), 5.0, 10.0]
GAMMA_LABELS = ['$\\gamma=-20$', '$\\gamma=-5$', '$\\gamma=0$', '$\\gamma=\\ln 2$', '$\\gamma=5$', '$\\gamma=10$']
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, legend=10.0, panels=11.0, groups=11.0, annotations=9.0)
WIDTH, HEIGHT = (7.0, 4.7)
LEVELS = np.linspace(0.0, 1.0, 26)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def array_signature(values):
    a = np.ascontiguousarray(np.asarray(values, dtype=float))
    return dict(shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())

def read_grid(path, column):
    with gzip.open(path, 'rt', newline='') as f:
        data = list(csv.DictReader(f))
    x = np.unique([float(r['w1']) for r in data])
    y = np.unique([float(r['w2']) for r in data])
    assert len(data) == len(x) * len(y) == 2601
    values = np.full((len(y), len(x)), np.nan)
    seen = set()
    for r in data:
        j, i = (int(np.searchsorted(x, float(r['w1']))), int(np.searchsorted(y, float(r['w2']))))
        assert (i, j) not in seen
        seen.add((i, j))
        values[i, j] = float(r[column])
    assert np.isfinite(values).all()
    shifted = values - np.min(values)
    scale = float(np.percentile(shifted, 90.0))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.max(shifted))
    relative = np.zeros_like(values) if scale <= 0 else np.clip(shifted / scale, 0.0, 1.0)
    return (x, y, values, relative, scale)

def collection_signature(c):
    return dict(type=type(c).__name__, offsets=array_signature(c.get_offsets()), paths=[array_signature(p.vertices) for p in c.get_paths()], facecolors=array_signature(c.get_facecolors()), edgecolors=array_signature(c.get_edgecolors()), alpha=c.get_alpha(), clim=list(c.get_clim()), cmap=c.get_cmap().name, array=None if c.get_array() is None else array_signature(c.get_array()), levels=array_signature(c.levels))

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'lines.linewidth': 0.75, 'lines.markersize': 0.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def build():
    style()
    manifest = json.loads((REPO_ROOT / 'data/figures/supp01/toy_current_prior_landscapes_manifest.json').read_text())
    audit = json.loads(PRIOR_AUDIT.read_text())
    neutral = [p for p in manifest['panels'] if abs(p['pplus'] - 0.5) < 1e-12]
    assert len(neutral) == 6
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=150)
    axes = []
    records = []
    arrays = {}
    left = 1.0
    side = 0.86
    dx = 1.0
    bottom = 1.0
    dy = 1.12
    for row, (name, column) in enumerate(ROWS):
        y0 = bottom + (2 - row) * dy
        letter = f'({chr(97 + row)})'
        fig.text(0.14 / WIDTH, (y0 + side + 0.055) / HEIGHT, letter, fontsize=11.0, fontweight='bold', ha='center', va='bottom')
        fig.text(0.36 / WIDTH, (y0 + side + 0.055) / HEIGHT, name, fontsize=11.0, fontweight='bold', rotation=0, ha='left', va='bottom')
        for col, gamma in enumerate(GAMMAS):
            panel = next((p for p in neutral if abs(float(p['gamma']) - gamma) < 1e-12))
            path = REPO_ROOT / 'data/figures/supp01' / Path(panel['csv_gz']).name
            x, y, raw, z, scale = read_grid(path, column)
            key = f'r{row + 1}_c{col + 1}'
            arrays[key + '_objective'] = raw
            arrays[key + '_display'] = z
            x0 = left + col * dx
            ax = fig.add_axes([x0 / WIDTH, y0 / HEIGHT, side / WIDTH, side / HEIGHT])
            xx, yy = np.meshgrid(x, y)
            fill = ax.contourf(xx, yy, z, levels=LEVELS, cmap='viridis_r', vmin=0.0, vmax=1.0)
            ax.contour(xx, yy, z, levels=LEVELS, colors='black', alpha=0.17, linewidths=0.5)
            ax.set_xlim(0.5, 4.5)
            ax.set_ylim(0.5, 4.5)
            ax.set_aspect('equal', adjustable='box')
            ax.set_xticks([0.5, 3.0, 4.5], ['0.5', '3', '4.5'])
            ax.set_yticks([0.5, 3.0, 4.5], ['0.5', '3', '4.5'])
            ax.tick_params(axis='x', labelbottom=row == 2, length=2.0, pad=2.0, width=0.5)
            ax.tick_params(axis='y', labelleft=col == 0, length=2.0, pad=2.0, width=0.5)
            if row == 2:
                ax.get_xticklabels()[0].set_ha('left')
                ax.get_xticklabels()[-1].set_ha('right')
            if col == 0:
                ax.get_yticklabels()[0].set_va('bottom')
                ax.get_yticklabels()[-1].set_va('top')
            if col == 0:
                ax.set_ylabel('$w_2$', labelpad=5.0, fontsize=9.5, rotation=0, ha='right', va='center')
            if row == 0:
                fig.text((x0 + side / 2) / WIDTH, (y0 + side + 0.055) / HEIGHT, GAMMA_LABELS[col], fontsize=10.0, fontweight='regular', ha='center', va='bottom')
            old = audit['scientific_signature'][row * 6 + col]
            assert list(ax.get_xlim()) == old['xlim'] and list(ax.get_ylim()) == old['ylim']
            signatures = [collection_signature(c) for c in ax.collections]
            for a, b in zip(signatures, old['collections']):
                assert a == {k: b[k] for k in a}, f'Contour or color mismatch {key}'
            records.append(dict(panel=letter, grid_id=key, row=name, gamma=gamma, value_column=column, grid=str(path), grid_sha256=sha(path), raw=array_signature(raw), display=array_signature(z), objective_min=float(raw.min()), scale_90th_percentile=scale, contour_signature=signatures, contours_match_archived_audit=True, axis_box_inches=[x0, y0, side, side]))
            axes.append(ax)
    arrays['w1'] = x
    arrays['w2'] = y
    arrays['contour_levels'] = LEVELS
    fig.text((left + 2.5 * dx + side / 2) / WIDTH, 0.66 / HEIGHT, '$w_1$', fontsize=9.5, ha='center', va='center')
    cax = fig.add_axes([2.0 / WIDTH, 0.32 / HEIGHT, 3.85 / WIDTH, 0.12 / HEIGHT])
    cbar = fig.colorbar(fill, cax=cax, orientation='horizontal', ticks=[0.0, 1.0])
    cbar.ax.set_xticklabels(['lower relative $F$', 'higher relative $F$'], fontsize=9.0)
    cbar.ax.tick_params(length=2.0, pad=2.0, width=0.5)
    cbar.outline.set_linewidth(0.5)
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
    return (fig, records, arrays)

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
    expected = json.loads(COLLECTION.read_text())
    inputs = []
    for r in expected['inputs']:
        p = REPO_ROOT / r['copy']
        assert sha(p) == r['sha256']
        inputs.append(dict(path=str(p), sha256=sha(p)))
    for p in [PRIOR_AUDIT, REPO_ROOT / 'data/figures/supp01/Two_feature_objective_landscapes_restored_codex_v01.pdf']:
        inputs.append(dict(path=str(p), sha256=sha(p)))
    fig, panels, arrays = build()
    texts, overlaps = inspect_text(fig)
    assert not [t for t in texts if t['outside']], 'Clipped text'
    assert not overlaps, f'Text overlaps {overlaps}'
    stem = f'FigureS01_lower_gamma_v{args.version:02d}'
    for ext, opts in [('pdf', dict(metadata={'Title': 'Supplementary Figure S1', 'Subject': 'Archived two-feature objective landscapes'})), ('png', dict(dpi=600))]:
        with (out / f'{stem}.{ext}').open('xb') as f:
            fig.savefig(f, format=ext, **opts)
    with (out / 'plotted_values_v01.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    font = FontProperties(family='DejaVu Sans', size=9.0)
    minimum = min((TextPath((0, 0), c, prop=font).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    assert minimum >= 2.0
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), inputs=inputs, size_inches=[WIDTH, HEIGHT], size_mm=[WIDTH * 25.4, HEIGHT * 25.4], png_dpi=600, fonts_pt=FONTS, font_file=findfont(font), font_file_sha256=sha(findfont(font)), minimum_capital_or_numeral_height_mm=minimum, pdf_fonttype=42, color_map='viridis_r', normalization='Separate panel minimum subtraction and division by the 90th percentile of shifted values, clipped to [0,1], unchanged.', contour_levels=LEVELS.tolist(), contour_stroke_pt=0.5, contour_alpha=0.17, axes_stroke_pt=0.5, tick_length_pt=2.0, tick_padding_pt=2.0, statistical_uncertainty='No SEM or confidence intervals in this figure.', method_curve_palette='Not applicable to scalar-field panels. Continuous objective color encoding retained.', panel_count=3, scalar_field_count=18, row_labels=['(a)', '(b)', '(c)'], panels=panels, all_contours_and_colors_match_archived_audit=True, text_records=texts, text_overlaps=overlaps, clipped_text_count=0, environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__), changes=['Fixed 7.0 x 4.7 inch canvas', 'Requested font hierarchy at final size', 'One letter per row: (a) VG, (b) Exact BC, (c) BC mean field', 'Contour stroke increased from 0.32 to 0.5 pt', 'Method headings horizontal beside row letters; w2 axis labels horizontal', 'Gamma headings lowered to 0.055 inches above top-row plot edges', 'Axis and tick strokes 0.5 pt', 'No tight bounding-box export'], outputs={ext: sha(out / f'{stem}.{ext}') for ext in ['pdf', 'png']}, arrays_sha256=sha(out / 'plotted_values_v01.npz'))
    for r in inputs:
        assert sha(r['path']) == r['sha256']
    with (out / 'plot_provenance_v01.json').open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(dict(output_directory=str(out), size_inches=report['size_inches'], panel_count=3, scalar_field_count=18, all_contours_and_colors_match_archived_audit=True, minimum_capital_or_numeral_height_mm=minimum, text_overlaps=overlaps), indent=2))
    plt.close(fig)
if __name__ == '__main__':
    main()
