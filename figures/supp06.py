"""Restyle the archived 971-pair summary without recomputing any statistics.

Run with the project Python containing numpy, pandas and matplotlib.
Use a fresh --version on every run. Existing outputs are never overwritten.
"""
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s06_paired_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/supp06'
STEM = 'A1A2_paired_forest_polished_Khard4_validation_selected_971pairs_v07'
INPUT = REPO_ROOT / 'data/figures/supp06/A1A2_paired_forest_polished_Khard4_validation_selected_971pairs_v07_summary.csv'
PARENT = REPO_ROOT / 'data/figures/supp06/A1A2_paired_forest_polished_Khard4_validation_selected_971pairs_v07_provenance.json'
SIZE = (7.0, 3.8)
FONTS = dict(ticks=9.0, axes=9.5, headings=10.0, panels=11.0, groups=11.0)
METRICS = [('exact', 'Exact recovery\n' + '$(R_{\\mathrm{exact}}^{\\mathrm{BC}}-R_{\\mathrm{exact}}^{\\mathrm{VG}})$', [-0.1, 0.0, 0.1, 0.2, 0.3]), ('block', 'Block-level ' + '$F_1$' + '\n' + '$(F_{1,\\mathrm{block}}^{\\mathrm{BC}}-F_{1,\\mathrm{block}}^{\\mathrm{VG}})$', [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]), ('error', 'Test error\n' + '$(E_{\\mathrm{test}}^{\\mathrm{VG}}-E_{\\mathrm{test}}^{\\mathrm{BC}})$', [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])]
STYLES = {'A1': ('#0072B2', 'o'), 'A2': ('#D55E00', 's')}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    df = pd.read_csv(INPUT, float_precision='round_trip')
    parent = json.loads(PARENT.read_text())
    assert list(zip(df.dataset, df.M)) == [(d, m) for d in ['A1', 'A2'] for m in [10, 20, 30, 40, 50]]
    assert df.n.tolist() == [100, 100, 97, 96, 90, 100, 100, 99, 98, 91]
    assert int(df.n.sum()) == parent['retained_pairs'] == 971
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'path.simplify': False})
    fig = plt.figure(figsize=SIZE, dpi=150)
    y = np.arange(9, -1, -1)
    records = []
    panels = []
    for col, (key, label, ticks) in enumerate(METRICS):
        box = [0.79 + 2.1 * col, 0.78, 1.83, 2.57]
        ax = fig.add_axes(np.array(box) / np.array([*SIZE, *SIZE]))
        bounds = parent['new_axis_limits'][key]
        ax.set(xlim=bounds, ylim=(-0.5, 9.5), xticks=ticks, yticks=y)
        ax.set_yticklabels([str(m) for m in df.M] if col == 0 else [])
        ax.set_xlabel(label, labelpad=6, linespacing=1.2)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='0.88', linewidth=0.4)
        ax.grid(axis='y', color='0.92', linewidth=0.35)
        ax.axvline(0, color='0.30', linestyle=(0, (3.2, 2.4)), linewidth=0.65)
        ax.axhline(4.5, color='0.70', linewidth=0.5)
        ax.tick_params(axis='y', length=0, pad=4)
        for side in ['left', 'right', 'top']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('0.25')
        fig.text(box[0] / SIZE[0], 3.47 / SIZE[1], f'({chr(97 + col)})', fontsize=11, fontweight='bold', ha='left', va='bottom')
        for dataset, (color, marker) in STYLES.items():
            mask = df.dataset.eq(dataset)
            part = df[mask]
            mean = part[key + '_mean'].to_numpy()
            lo = part[key + '_bootstrap_lower'].to_numpy()
            hi = part[key + '_bootstrap_upper'].to_numpy()
            yy = y[mask]
            assert np.isfinite([mean, lo, hi]).all()
            assert np.all(lo <= mean) and np.all(mean <= hi)
            assert min(lo) >= bounds[0] and max(hi) <= bounds[1]
            artist = ax.errorbar(mean, yy, xerr=np.vstack([mean - lo, hi - mean]), fmt=marker, color=color, markersize=3.8, markeredgewidth=0, elinewidth=0.9, capsize=2.0, capthick=0.9, zorder=3)
            points, caps, bars = artist.lines
            np.testing.assert_array_equal(points.get_xdata(), mean)
            np.testing.assert_array_equal(points.get_ydata(), yy)
            segments = np.asarray(bars[0].get_segments())
            np.testing.assert_allclose(segments[:, :, 0], np.column_stack([lo, hi]), rtol=0, atol=1e-16)
            np.testing.assert_array_equal(segments[:, :, 1], np.column_stack([yy, yy]))
            records.append(dict(panel=col, metric=key, dataset=dataset, M=part.M.tolist(), n=part.n.tolist(), mean=mean.tolist(), lower=lo.tolist(), upper=hi.tolist(), y=yy.tolist(), color=color, orientation='VG-minus-BC' if key == 'error' else 'BC-minus-VG'))
        panels.append(dict(box_inches=box, xlim=bounds, ylim=[-0.5, 9.5], xticks=ticks))
        if col == 0:
            fig.text(0.53 / SIZE[0], 3.47 / SIZE[1], '$M_{\\mathrm{tr}}$', fontsize=9.5, ha='center', va='bottom')
            for dataset, yy in [('A1', 7), ('A2', 2)]:
                fig.text(0.17 / SIZE[0], (0.78 + (yy + 0.5) / 10 * 2.57) / SIZE[1], dataset, fontsize=11, fontweight='bold', ha='center', va='center')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for obj in fig.findobj(Text):
        if not obj.get_visible() or not obj.get_text().strip():
            continue
        b = obj.get_window_extent(renderer)
        if not b.width or not b.height:
            continue
        texts.append(dict(text=obj.get_text(), size=obj.get_fontsize(), weight=obj.get_fontweight(), bbox=list(b.extents)))
    clipped = [t for t in texts if t['bbox'][0] < 0 or t['bbox'][1] < 0 or t['bbox'][2] > fig.bbox.width or (t['bbox'][3] > fig.bbox.height)]
    overlaps = []
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            aa, bb = (a['bbox'], b['bbox'])
            if min(aa[2], bb[2]) - max(aa[0], bb[0]) > 0.5 and min(aa[3], bb[3]) - max(aa[1], bb[1]) > 0.5:
                overlaps.append([a['text'], b['text']])
    audit = dict(clipped=clipped, overlaps=overlaps, text_records=texts)
    (out / 'layout_audit_v01.json').write_text(json.dumps(audit, indent=2))
    assert not clipped and (not overlaps), audit
    stem = f'FigureS06_BC_VG_paired_PRE_lowercase_v{args.version:02d}'
    fig.savefig(out / (stem + '.pdf'))
    fig.savefig(out / (stem + '.png'), dpi=600)
    plt.close(fig)
    record = dict(scope='Style-only redraw of archived means and bootstrap endpoints. No fitting, selection or resampling.', command=[sys.executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), inputs=[dict(path=str(p), sha256=sha(p)) for p in [INPUT, PARENT]], environment=dict(python=sys.version, platform=platform.platform(), matplotlib=matplotlib.__version__, numpy=np.__version__, pandas=pd.__version__), font_family='DejaVu Sans', fonts_pt=FONTS, canvas_inches=SIZE, png_dpi=600, preserved_selection_and_bootstrap=parent, panels=panels, plotted_summary=records, output_sha256={ext: sha(out / (stem + '.' + ext)) for ext in ['pdf', 'png']})
    (out / 'plot_provenance_v01.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(output=str(out), paired_repeats=int(df.n.sum()), points=30, intervals=30, clipped=clipped, overlaps=overlaps)))
if __name__ == '__main__':
    main()
