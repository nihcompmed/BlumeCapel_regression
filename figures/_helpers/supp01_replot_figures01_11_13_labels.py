#!/usr/bin/env python3
"""Typography-only review variants, using preserved plotting code and data.

Figures 01 and 11 have the same physical width and font sizes by role.
All outputs are exclusive creations. No original plots or TeX are modified.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
from types import SimpleNamespace

from replot_larger_labels import ROOT, sha, scientific_signature, array_signature
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
from PIL import Image

SOURCES = {
    1: ROOT/'Biowulfmirror/biowulf_vg2bc_upload/scripts/plot_toy_current_prior_delta_sweep_landscapes.py',
    11: ROOT/'bc261116_current_prior_bc_only_5x6_v01/scripts/plot_bc_only_active.py',
    13: ROOT/'plotfigures/plot_compute_matched_seed_budget_gap_v01.py',
}
ORIGINAL_STEMS = {
    1: 'Figure01_Two_feature_objective_landscapes',
    11: 'Figure11_BC_sign_prior_landscapes',
    13: 'Figure13_Compute_matched_BC_VG_comparison',
}
SUFFIX = {1: '_fonts_matched_Figure11_v01', 11: '_larger_labels_v01', 13: '_larger_labels_v01'}


def import_source(n):
    path = SOURCES[n]
    if n == 11:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f'original_plot_{n}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(n, old, baseline):
    captured = []
    original_save = Figure.savefig
    previous_argv = sys.argv[:]
    def capture(fig, *args, **kwargs):
        captured.append(fig)
        return original_save(fig, *args, **kwargs)
    Figure.savefig = capture
    try:
        if n == 1:
            inputs_dir = ROOT/'figure_audits/main3_current_prior_261116_v01/recomputed'
            # Resolve only the already audited local grids, not stale paths in the manifest.
            old.panel_grid_path = lambda panel, folder: folder/'grids'/Path(panel['csv_gz']).name
            old.plot_figure(SimpleNamespace(input_dir=inputs_dir, output=baseline,
                row_mode='main3', percentile=90, dpi=300, copy_to_manuscript_plots=False))
            inputs = [inputs_dir/'toy_current_prior_landscapes_manifest.json']
            inputs += sorted((inputs_dir/'grids').glob('*.csv.gz'))
        elif n == 11:
            inputs_dir = ROOT/'bc261116_current_prior_bc_only_5x6_v01/results'
            sys.argv = [str(SOURCES[n]), '--input-dir', str(inputs_dir), '--output', str(baseline)]
            old.main()
            inputs = [inputs_dir/'toy_current_prior_landscapes_manifest.json']
            manifest = json.loads(inputs[0].read_text())
            inputs += sorted({inputs_dir/'grids'/Path(p['csv_gz']).name for p in manifest['panels']})
        else:
            old.OUT_DIRS = []
            old.make_plot()
            fig = plt.gcf()
            fig.savefig(baseline, dpi=450, bbox_inches='tight')
            inputs = [old.GAP_CSV, old.RATIO_CSV]
    finally:
        Figure.savefig = original_save
        sys.argv = previous_argv
    assert len(captured) == 1
    return captured[0], inputs


def signature(fig):
    result = scientific_signature(fig)
    for record, ax in zip(result, [a for a in fig.axes if a.axison]):
        record['patches'] = [dict(type=type(p).__name__,
            vertices=array_signature(p.get_patch_transform().transform(p.get_path().vertices)),
            facecolor=str(p.get_facecolor()), edgecolor=str(p.get_edgecolor()),
            hatch=p.get_hatch(), alpha=p.get_alpha(), linewidth=p.get_linewidth())
            for p in ax.patches]
        for entry, collection in zip(record['collections'], ax.collections):
            entry['clim'] = list(collection.get_clim())
            entry['cmap'] = collection.get_cmap().name
            entry['array'] = None if collection.get_array() is None else array_signature(collection.get_array())
            if hasattr(collection, 'levels'):
                entry['levels'] = array_signature(collection.levels)
    return result


def revise(n, fig):
    fig.canvas.draw()
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize()*1.6)
    changes = ['Text enlarged by 1.6 relative to the original plotting script',
               'Spacing adjusted to accommodate text']
    if n in (1, 11):
        # Fixed-width export, with no tight cropping: matching source sizes also
        # means matching displayed sizes at any common manuscript insertion width.
        fig.set_size_inches(14.6, 7.4 if n == 1 else 11.5)
        panels = fig.axes[:-1]
        for ax in panels:
            ax.tick_params(labelsize=12.8)
            ax.xaxis.label.set_fontsize(16)
            ax.yaxis.label.set_fontsize(16)
            ax.title.set_fontsize(19.2)
            for text in ax.texts:
                text.set_fontsize(16)
        fig.axes[-1].tick_params(labelsize=12.8)
        fig.axes[-1].xaxis.label.set_fontsize(16)
        if n == 1:
            fig.subplots_adjust(left=.15, right=.985, top=.93, bottom=.20,
                                wspace=.17, hspace=.18)
            for ax in panels:
                ax.set_xticks([.5,3,4.5], labels=['0.5','3','4.5'], fontsize=12.8)
                ax.set_yticks([.5,3,4.5], labels=['0.5','3','4.5'], fontsize=12.8)
                ax.set_xlabel('')
            for ax, label in zip(panels[::6], ['VG', 'Exact BC', 'BC']):
                ax.texts[0].set_text(label)
                ax.texts[0].set_x(-.56)
            fig.text((.15+.985)/2, .116, '$w_1$', ha='center', va='center', fontsize=16)
            fig.axes[-1].set_position([.30,.060,.55,.023])
            changes += ['Ticks at 0.5, 3 and 4.5 on both axes',
                        'One shared w1 label and simple VG / Exact BC / BC row names',
                        'Font family and sizes by role match Figure 11 at a common displayed width',
                        'Smaller displayed text than the previous 4.25-inch 9/10-pt Figure01']
        else:
            fig.subplots_adjust(left=.24, right=.985, top=.94, bottom=.155,
                                wspace=.17, hspace=.16)
            for ax in panels[::6]:
                ax.texts[0].set_x(-.70)
            fig.axes[-1].set_position([.32,.061,.55,.026])
        for ax in panels:
            xticks=ax.get_xticklabels()
            yticks=ax.get_yticklabels()
            if xticks:
                xticks[0].set_ha('left')
                xticks[-1].set_ha('right')
            if yticks:
                yticks[0].set_va('bottom')
                yticks[-1].set_va('top')
        changes += ['Boundary tick labels aligned inward to prevent corner and inter-panel collisions']
    else:
        fig.set_size_inches(15.4, 9.4)
        fig.subplots_adjust(left=.14, right=.985, bottom=.15, top=.86,
                            wspace=.72, hspace=.44)
        for ax in fig.axes[-5:]:
            ax.set_xlabel('$C$ in VG-path\nequivalents', fontsize=20.8)
            ax.get_xticklabels()[-1].set_ha('right')
        fig.texts[0].set_x(.015)
        fig.texts[0].set_y(.51)
        fig.legends[0].set_bbox_to_anchor((.54,.99))
        changes += ['Bottom axis labels wrapped onto two lines']
    fig.canvas.draw()
    return changes


def text_records(fig):
    renderer = fig.canvas.get_renderer()
    selected = list(fig.texts)
    for legend in fig.legends:
        selected.extend(legend.get_texts())
    for ax in fig.axes:
        selected.extend([ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts])
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            low, high = sorted(limits)
            for tick in axis.get_major_ticks():
                if low-1e-12 <= tick.get_loc() <= high+1e-12:
                    selected.extend([tick.label1, tick.label2])
            selected.append(axis.get_offset_text())
    records=[]
    for text in selected:
        if not text.get_visible() or not text.get_text():
            continue
        bbox = text.get_window_extent(renderer)
        records.append(dict(text=text.get_text(), fontsize_pt=text.get_fontsize(),
            bounds_px=list(bbox.extents),
            outside_canvas=bool(bbox.x0 < 0 or bbox.y0 < 0 or bbox.x1 > fig.bbox.width or bbox.y1 > fig.bbox.height)))
    overlaps=[]
    for i, a in enumerate(records):
        for b in records[i+1:]:
            x0,y0,x1,y1=a['bounds_px']; xx0,yy0,xx1,yy1=b['bounds_px']
            if min(x1,xx1)-max(x0,xx0)>1 and min(y1,yy1)-max(y0,yy0)>1:
                overlaps.append([a['text'],b['text']])
    return records, overlaps


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--figures', type=int, nargs='+', default=[1,11,13])
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    baseline_dir=args.output_dir/'baselines'
    baseline_dir.mkdir()
    for n in args.figures:
        print(f'Building Figure{n:02d}', flush=True)
        plt.close('all'); mpl.rcdefaults()
        old=import_source(n)
        original=ROOT/'newest manuscript/main_text_figures_renamed_261124_v01'/(ORIGINAL_STEMS[n]+'.png')
        original_hash=sha(original)
        baseline=baseline_dir/(ORIGINAL_STEMS[n]+'.png')
        fig, inputs=build(n, old, baseline)
        with Image.open(original) as a, Image.open(baseline) as b:
            comparison={'original_pixels':list(a.size), 'baseline_pixels':list(b.size)}
            if a.size==b.size:
                aa=np.asarray(a.convert('RGB')); bb=np.asarray(b.convert('RGB'))
                comparison['identical_pixel_fraction']=float(np.mean(np.all(aa==bb,axis=2)))
                comparison['mean_absolute_channel_error']=float(np.abs(aa.astype(np.int16)-bb.astype(np.int16)).mean())
        before=signature(fig)
        changes=revise(n,fig)
        after=signature(fig)
        assert before==after, 'Scientific data or style changed'
        records, overlaps=text_records(fig)
        stem=args.output_dir/(ORIGINAL_STEMS[n]+SUFFIX[n])
        mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
        for suffix, kwargs in [('.png',dict(dpi=450)), ('.pdf',{})]:
            with stem.with_suffix(suffix).open('xb') as stream:
                fig.savefig(stream, format=suffix[1:], **kwargs)
        assert sha(original)==original_hash
        audit=dict(figure=n, original=str(original), original_sha256=original_hash,
            original_script=str(SOURCES[n]), original_script_sha256=sha(SOURCES[n]),
            replot_script=str(Path(__file__).resolve()), replot_script_sha256=sha(__file__),
            inputs=[dict(path=str(p),sha256=sha(p)) for p in inputs],
            baseline_comparison=comparison, allowed_changes=changes,
            exported_inches=list(fig.get_size_inches()),
            base_font_sizes_pt=sorted({r['fontsize_pt'] for r in records}),
            effective_base_font_sizes_at_7in_pt=sorted({round(r['fontsize_pt']*7/fig.get_size_inches()[0],2) for r in records}),
            data_artist_geometry_styles_and_normalization_unchanged=True,
            scientific_signature=after, text_records=records,
            clipped_text_count=sum(r['outside_canvas'] for r in records), overlapping_text=overlaps,
            outputs=[dict(path=str(stem.with_suffix(ext).resolve()),sha256=sha(stem.with_suffix(ext))) for ext in ['.png','.pdf']])
        with stem.with_suffix('.json').open('x') as stream:
            json.dump(audit,stream,indent=2); stream.write('\n')
        print(json.dumps({key:audit[key] for key in ['figure','baseline_comparison','exported_inches','base_font_sizes_pt','effective_base_font_sizes_at_7in_pt','clipped_text_count','overlapping_text']}),flush=True)


if __name__=='__main__':
    main()
