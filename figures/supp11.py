"""Restyle S10 using the archived selected-support observations, with no refitting."""
from blumecapel.paths import ROOT as REPO_ROOT
import os
from pathlib import Path
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='FigureS10_mpl_'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd
HERE = REPO_ROOT / 'data/figures/supp11'
INPUT = REPO_ROOT / 'data/figures/supp11/bc_selected_support_M30_original_rows_v01.csv.gz'
ORIGINAL = REPO_ROOT / 'figures/_helpers/support_distributions.py'
HISTORICAL = REPO_ROOT / 'data/figures/supp11/task021_bc_selected_support_m_p_absq_distributions_Mtr30_summary.csv'
SIZE = (7.0, 5.2)
DATASETS = [('A1b', 'A1', '#0072B2'), ('A2', 'A2', '#009E73')]
VARIABLES = [('m', '$m_i$'), ('p', '$p_i$'), ('abs_q', '$|2p_i-1|$')]
BOXES = [(0.82, 3.0, 1.82, 1.8), (2.92, 3.0, 1.82, 1.8), (5.02, 3.0, 1.82, 1.8), (0.82, 0.9, 1.82, 1.8), (2.92, 0.9, 1.82, 1.8), (5.02, 0.9, 1.82, 1.8)]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def original_draw_function():
    tree = ast.parse(ORIGINAL.read_text())
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'draw_violin_panel'))
    namespace = dict(mpl=mpl, np=np, pd=pd)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(ORIGINAL), 'exec'), namespace)
    return namespace['draw_violin_panel']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem = f'FigureS10_PRE_style_v{args.version:02d}'
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 10, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'path.simplify': False})
    data = pd.read_csv(INPUT)
    assert len(data) == 28470 and (data.M == 30).all() and (data.row_type == 'selected').all()
    candidate_keys = ['dataset', 'gamma_reported', 'repeat', 'path_seed', 'direction', 'checkpoint_index']
    assert not data.duplicated(candidate_keys + ['feature_idx']).any()
    assert (data.support_truncated == 0).all()
    for _, group in data.groupby(candidate_keys):
        assert group.K.nunique() == 1 and len(group) == int(group.K.iloc[0])
        np.testing.assert_array_equal(np.sort(group.selected_rank), np.arange(1, len(group) + 1))
    assert np.isfinite(data[['m', 'p', 'abs_q']]).all().all()
    assert data[['m', 'p', 'abs_q']].ge(0).all().all() and data[['m', 'p', 'abs_q']].le(1).all().all()
    gammas = sorted((float(g) for g in data.gamma_reported.unique()))
    assert len(gammas) == 8
    old_draw = original_draw_function()
    arrays = {}
    panels = []
    summary = []
    fig = plt.figure(figsize=SIZE, dpi=150)
    for row, (dataset, label, color) in enumerate(DATASETS):
        for column, (variable, title) in enumerate(VARIABLES):
            panel = row * 3 + column
            box = BOXES[panel]
            ax = fig.add_axes(np.array(box) / np.array([SIZE[0], SIZE[1], SIZE[0], SIZE[1]]))
            values = [data[(data.dataset == dataset) & np.isclose(data.gamma_reported, g)][variable].to_numpy(dtype=float) for g in gammas]
            positions = np.arange(1, 9, dtype=float)
            parts = ax.violinplot(values, positions=positions, widths=0.76, showmeans=False, showextrema=False, showmedians=False, points=100, bw_method='scott')
            reference_fig, reference_ax = plt.subplots()
            old_draw(reference_ax, data, dataset, variable, gammas, fill_color=color)
            reference_bodies = reference_ax.collections[:8]
            for gi, (body, old_body, vals) in enumerate(zip(parts['bodies'], reference_bodies, values, strict=True)):
                key = f'{dataset}_{variable}_g{gi:02d}'
                vertices = body.get_paths()[0].vertices
                np.testing.assert_array_equal(vertices, old_body.get_paths()[0].vertices)
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(0.28)
                body.set_linewidth(0.55)
                q25, median, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
                pos = positions[gi]
                medline, = ax.plot([pos - 0.25, pos + 0.25], [median, median], color=color, linewidth=1.0)
                iqrline, = ax.plot([pos, pos], [q25, q75], color=color, linewidth=1.2, alpha=0.95)
                np.testing.assert_array_equal(medline.get_xydata(), reference_ax.lines[2 * gi].get_xydata())
                np.testing.assert_array_equal(iqrline.get_xydata(), reference_ax.lines[2 * gi + 1].get_xydata())
                arrays[key + '_samples'] = vals
                arrays[key + '_vertices'] = vertices
                arrays[key + '_quantiles'] = np.array([q25, median, q75])
                group = data[(data.dataset == dataset) & np.isclose(data.gamma_reported, gammas[gi])]
                assert group['repeat'].nunique() == 20
                summary.append(dict(dataset=dataset, gamma_reported=gammas[gi], variable=variable, n=len(vals), repeats=20, q25=q25, median=median, q75=q75))
            plt.close(reference_fig)
            ax.set(xlim=(0.35, 8.65), ylim=(-0.03, 1.03), xticks=positions, yticks=[0, 0.25, 0.5, 0.75, 1])
            ax.grid(True, color='#d7d7d7', linewidth=0.35, alpha=0.7)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, pad=6, fontweight='normal', fontsize=10)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xticklabels([f'{g:.1f}' for g in gammas], rotation=70, ha='right')
            if column > 0:
                ax.tick_params(labelleft=False)
            panels.append(dict(panel=panel, dataset=dataset, variable=variable, color=color, box_inches=box, xlim=[0.35, 8.65], ylim=[-0.03, 1.03]))
        center = BOXES[row * 3][1] + 0.9
        fig.text(0.22 / SIZE[0], (center + 0.13) / SIZE[1], f'({chr(97 + row)})', ha='center', va='center', fontsize=11, fontweight='bold')
        fig.text(0.22 / SIZE[0], (center - 0.13) / SIZE[1], label, ha='center', va='center', fontsize=11, fontweight='bold')
    fig.text(0.54, 0.045, 'Reported $\\gamma$', ha='center', va='center', fontsize=9.5)
    table = pd.DataFrame(summary)
    table.to_csv(out / 'plotted_quantiles_v01.csv', index=False)
    historical = pd.read_csv(HISTORICAL)
    for r in summary:
        old = historical[(historical.dataset == r['dataset']) & np.isclose(historical.gamma_reported, r['gamma_reported'])].iloc[0]
        assert int(old['n']) == r['n']
        for q in ['q25', 'median', 'q75']:
            assert abs(r[q] - old[r['variable'] + '_' + q]) < 2e-15
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_records = []
    boxes = []
    clipped = []
    overlaps = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        b = text.get_window_extent(renderer)
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.width or (b.y1 > fig.bbox.height):
            clipped.append(text.get_text())
        text_records.append(dict(text=text.get_text(), fontsize_pt=text.get_fontsize(), fontweight=text.get_fontweight(), rotation=text.get_rotation(), bbox_pixels=list(b.extents)))
        boxes.append((text.get_text(), b))
    for i, (name, b) in enumerate(boxes):
        for other, c in boxes[i + 1:]:
            if min(b.x1, c.x1) - max(b.x0, c.x0) > 1 and min(b.y1, c.y1) - max(b.y0, c.y0) > 1:
                overlaps.append([name, other])
    (out / 'layout_check_v01.json').write_text(json.dumps(dict(clipped=clipped, overlaps=overlaps), indent=2))
    assert not clipped and (not overlaps), (clipped, overlaps)
    np.savez_compressed(out / 'plotted_values_v01.npz', **arrays)
    fig.savefig(out / f'{stem}.png', dpi=600, facecolor='white', transparent=False)
    fig.savefig(out / f'{stem}.pdf', facecolor='white', transparent=False)
    plt.close(fig)
    caption = '% Designed at 7.0 x 5.2 inches. Use figure* in a two-column manuscript.\n% Insert at the designed width without a height cap or other scaling.\n\\begin{figure}[t]\n\\centering\n\\includegraphics[width=7.0in]{FigureS10.pdf}\n\\caption{Full-BC selected-support distributions for (a) A1 and (b) A2 at $M_{\\mathrm{tr}}=30$. Columns show activity $m_i$, conditional positive-sign probability $p_i$, and sign resolution $|2p_i-1|$. At each sampled reported $\\gamma$, the distributions pool features retained by the BC hard-support rule across 20 repeats, five initialization paths, and both sweep directions. Each retained feature at each path-specific validation-selected checkpoint contributes one observation. Violin widths show the smoothed density, scaled to the same maximum width for each violin. Horizontal bars mark medians and vertical bars span the 25th to 75th percentiles. The sampled $\\gamma$ values are displayed at equally spaced positions.}\n\\label{fig:supp_a1a2_bc_selected_mpq_Mtr30}\n\\end{figure}\n'
    (out / 'FigureS10_include_PRE_style_v01.tex').write_text(caption)
    report = dict(command=[sys.executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), canvas_inches=SIZE, png_dpi=600, inputs=[dict(path=str(p), sha256=sha(p)) for p in [INPUT, HISTORICAL, ORIGINAL]], environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__, matplotlib=mpl.__version__), selected_rows=len(data), repeats_per_dataset_gamma=20, initializations_per_repeat=5, sweep_directions=['forward', 'backward'], path_checkpoints_per_dataset_gamma=200, gammas=gammas, panels=panels, statistics=dict(violin='Gaussian KDE', bandwidth='Scott', density_points=100, width=0.76, quantiles=[0.25, 0.5, 0.75], quantile_method='linear', equal_maximum_width=True, density_support='sample minimum through sample maximum', median_linewidth_pt=1.0, iqr_linewidth_pt=1.2, violin_outline_pt=0.55, fill_alpha=0.28), source_equivalence=dict(density_polygons_identical=True, quantile_lines_identical=True, historical_summary_matches=True), text_records=text_records, text_overlaps=overlaps, clipped_text_count=len(clipped), arrays_sha256=sha(out / 'plotted_values_v01.npz'), outputs={e: sha(out / f'{stem}.{e}') for e in ['pdf', 'png']}, scope='Restyling archived pooled selected-support distributions. No refitting, resampling, or new candidate selection. Quartiles are descriptive spread, not SEM or confidence intervals.')
    (out / 'plot_provenance_v01.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(output=str(out), observations=len(data), violins=48, original_density_and_quantile_match=True, text_overlaps=overlaps), indent=2))
if __name__ == '__main__':
    main()
