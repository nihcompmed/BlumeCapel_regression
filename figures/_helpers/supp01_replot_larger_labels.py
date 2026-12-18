#!/usr/bin/env python3
"""Review-only typography variants for Figures 05, 06 and 08.

Import the original plotting functions and reuse saved scientific results.
Capture a baseline before changing text sizes or presentation. Never overwrite
an output. Scientific artist geometry and styles must match before and after.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'plotfigures/.matplotlib'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd
from PIL import Image

SOURCES = {
    5: 'plotfigures/plot_task021_A2_Mtr30_gamma_matched_activity_coeff_anatomy_compact5.py',
    6: 'plotfigures/plot_task021_ablation_Mtr30_gamma_sweep_polished_variants.py',
    8: 'plotfigures/plot_task024_highrho_noise_sweep_combined.py',
}
STEMS = {
    5: 'Figure05_A2_activity_and_coefficient_concentration',
    6: 'Figure06_Gamma_sweep_ablation_comparison',
    8: 'Figure08_High_correlation_noise_sweep',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def import_source(n):
    path = ROOT/SOURCES[n]
    spec = importlib.util.spec_from_file_location(f'original_{n}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(n, old):
    if n == 5:
        old.set_style()
        old.save_figure = lambda fig, *args, **kwargs: fig
        args = SimpleNamespace(dataset='A2', mtr=30, include_coordinate_row=True,
                               coordinate_csv=old.DEFAULT_COORDINATE_CSV, dpi=450)
        return old.plot(args), [old.TOP80_CSV, old.SUMMARY_CSV, old.DEFAULT_COORDINATE_CSV], 450
    if n == 6:
        old.set_style()
        old.save_figure = lambda fig, *args, **kwargs: fig
        path = ROOT/'plotfigures/output/task021_ablation_Mtr30_gamma_sweep_validation_best_polished_Khard_ticks_2_3_4_blockF1_ymin045_markerless_logx_summary_v02.csv'
        data = pd.read_csv(path)
        return old.plot_combined(data, Path('.'), 450, 30, xscale='log'), [path], 450
    old.setup_style()
    paths = [old.OUTPUT_DIR/'task024_highrho_noise_sweep_exactK4_M30_summary_v01.csv',
             old.OUTPUT_DIR/'task024_highrho_noise_sweep_gamma_matched_M30_summary_v01.csv']
    exact, gamma = [pd.read_csv(p) for p in paths]
    fig = plt.figure(figsize=(15.4, 15.8), constrained_layout=True)
    gs = fig.add_gridspec(nrows=7, ncols=4, height_ratios=[0.20, 1.1, 1, 1, 1, 1, 1])
    header_axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for ax in header_axes:
        ax.axis('off')
    header_axes[0].text(0.0, 0.5, r'Exact $K_{\mathrm{hard}}=4$',
                        ha='left', va='center', fontsize=12, fontweight='bold')
    exact_axes = np.array([fig.add_subplot(gs[1, i]) for i in range(4)])
    old.draw_exact_row(exact_axes, exact)
    gamma_axes = np.array([[fig.add_subplot(gs[2+r, c]) for c in range(4)] for r in range(5)])
    old.draw_gamma_rows(gamma_axes, gamma)
    gamma_axes[0, 0].text(-0.02, 1.22, r'Matched $\gamma$',
        transform=gamma_axes[0, 0].transAxes, ha='left', va='bottom',
        fontsize=12, fontweight='bold', clip_on=False)
    for ax, title in zip(gamma_axes[0], [r'realized $K_{\mathrm{hard}}$',
        r'$E_{\mathrm{VG}}-E_{\mathrm{BC}}$',
        r'$F_{1,\mathrm{exact}}^{\mathrm{BC}}-F_{1,\mathrm{exact}}^{\mathrm{VG}}$',
        r'$F_{1,\mathrm{block}}^{\mathrm{BC}}-F_{1,\mathrm{block}}^{\mathrm{VG}}$']):
        ax.set_title(title)
    return fig, paths, 300


def array_signature(values):
    a = np.ascontiguousarray(np.asarray(values, dtype=float))
    return {'shape': list(a.shape), 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}


def scientific_signature(fig):
    result = []
    for ax in fig.axes:
        if not ax.axison:
            continue
        record = {'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()),
                  'xscale': ax.get_xscale(), 'yscale': ax.get_yscale(),
                  'lines': [], 'collections': []}
        for line in ax.lines:
            record['lines'].append({'xy': array_signature(line.get_xydata()),
                'color': str(line.get_color()), 'style': line.get_linestyle(),
                'width': line.get_linewidth(), 'marker': str(line.get_marker()),
                'markersize': line.get_markersize(), 'alpha': line.get_alpha()})
        for collection in ax.collections:
            record['collections'].append({'type': type(collection).__name__,
                'offsets': array_signature(collection.get_offsets()),
                'paths': [array_signature(p.vertices) for p in collection.get_paths()],
                'facecolors': array_signature(collection.get_facecolors()),
                'edgecolors': array_signature(collection.get_edgecolors()),
                'linewidths': array_signature(collection.get_linewidths()),
                'alpha': collection.get_alpha()})
        result.append(record)
    return result


def enlarge(n, fig, old, factor):
    fig.canvas.draw()
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize()*factor)
    changes = [f'All text enlarged by factor {factor:g}',
               'Panel spacing adjusted to fit enlarged text']
    if n == 5:
        fig.set_size_inches(17.8, 10.8)
        fig.subplots_adjust(left=0.075, right=0.99, bottom=0.075, top=0.88,
                            wspace=0.34, hspace=0.78)
        for ax, gamma in zip(fig.axes[:6], old.PANEL_GAMMA_OLD):
            ax.set_title(rf'$\gamma={gamma:g}+\ln 2$'+'\n'+
                         rf'$\approx {old.gamma_reported(gamma):.2f}$',
                         fontsize=13*factor, pad=7)
            ax.get_xticklabels()[0].set_ha('right')
            ax.get_yticklabels()[0].set_va('bottom')
        bottom = fig.axes[-1]
        bottom.set_yticks([1, 4, 10, 30, 100, 300])
        bottom.set_yticklabels(['1','4','10','30','100','300'], fontsize=10.8*factor)
        changes += ['Gamma headings wrapped without changing values',
                    'Bottom logarithmic y ticks omit 3 and 5; retain reference 4 and all data']
    elif n == 6:
        fig.set_size_inches(17.0, 7.6)
        fig.subplots_adjust(left=0.12, right=0.992, bottom=0.20, top=0.80,
                            wspace=0.43, hspace=0.33)
        fig.axes[1].set_title('Exact-support\nF1', fontsize=10.8*factor, pad=7)
        fig.axes[4].set_title('Weighted sign\nuncertainty', fontsize=10.8*factor, pad=7)
        for i in [0, 5]:
            fig.axes[i].texts[0].set_x(-0.55)
        for i in [3, 8]:
            fig.axes[i].set_yticks([1,2,4,10,100,200])
            fig.axes[i].set_yticklabels(['1','2','4','10','100','200'], fontsize=8.8*factor)
        old_ticks = list(fig.axes[5].get_xticks())
        ticks = [old_ticks[i] for i in [0,2,4,6,8]]
        for ax in fig.axes[5:]:
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{x:.1f}' for x in ticks], rotation=34,
                               ha='right', fontsize=8.6*factor)
        changes += ['Two column headings wrapped without changing wording',
                    'Logarithmic K ticks omit 3; retain reference 4 and all data',
                    'Displayed gamma ticks reduced to 0.9, 1.7, 3.7, 8.7, 15.7']
    else:
        fig.set_size_inches(15.4, 17.8)
        fig.axes[0].get_subplotspec().get_gridspec().set_height_ratios([0.48,1.1,1,1,1,1,1])
        paired = fig.axes[7]
        handles, labels = paired.get_legend_handles_labels()
        paired.get_legend().remove()
        fig.axes[3].legend(handles, labels, loc='center left',
                           frameon=False, fontsize=8.8*factor)
        for ax in fig.axes[8::4]:
            ax.set_yticks([1,2,4,10,30,100,200])
            ax.set_yticklabels(['1','2','4','10','30','100','200'], fontsize=8.5*factor)
        for ax in fig.axes[8:]:
            ticks = [0.943147,1.693147,3.693147,9.693147,15.693147]
            ax.set_xticks(ticks)
            ax.set_xticklabels(['0.9','1.7','3.7','9.7','15.7'], rotation=35,
                               ha='right', fontsize=8.5*factor)
        changes += ['Logarithmic K ticks omit 3 and 5; retain reference 4 and all data',
                    'Gamma tick 6.7 omitted to separate adjacent enlarged labels',
                    'Paired-difference legend moved above its panel to clear curves']
    fig.canvas.draw()
    return changes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', type=int, nargs='+', default=[5,6,8])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--font-factor', type=float, default=1.6)
    args=parser.parse_args()
    for folder in [args.output_dir,args.baseline_dir]:
        folder.mkdir(parents=True,exist_ok=True)
    for n in args.figures:
        for folder,suffixes in [(args.output_dir,['.png','.pdf','.json']),
                                (args.baseline_dir,['.png'])]:
            for suffix in suffixes:
                p=folder/(STEMS[n]+('_larger_labels_v01' if folder==args.output_dir else '')+suffix)
                if p.exists(): raise FileExistsError(f'Refusing overwrite: {p}')
        print(f'Building Figure{n:02d} from preserved source/results', flush=True)
        plt.close('all')
        mpl.rcdefaults()
        old=import_source(n)
        fig,inputs,baseline_dpi=build(n,old)
        baseline=args.baseline_dir/(STEMS[n]+'.png')
        fig.savefig(baseline,dpi=baseline_dpi,bbox_inches='tight')
        original=ROOT/'newest manuscript/main_text_figures_renamed_261124_v01'/(STEMS[n]+'.png')
        with Image.open(original) as a,Image.open(baseline) as b:
            comparison={'original_pixels':list(a.size),'baseline_pixels':list(b.size)}
            if a.size==b.size:
                aa=np.asarray(a.convert('RGB'));bb=np.asarray(b.convert('RGB'))
                comparison['identical_pixel_fraction']=float(np.mean(np.all(aa==bb,axis=2)))
                comparison['mean_absolute_channel_error']=float(np.abs(aa.astype(float)-bb).mean())
        scientific_before=scientific_signature(fig)
        changes=enlarge(n,fig,old,args.font_factor)
        scientific_after=scientific_signature(fig)
        assert scientific_before==scientific_after,'Scientific content or style changed'
        mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
        stem=args.output_dir/(STEMS[n]+'_larger_labels_v01')
        fig.savefig(stem.with_suffix('.png'),dpi=450,bbox_inches='tight')
        fig.savefig(stem.with_suffix('.pdf'),bbox_inches='tight')
        with Image.open(stem.with_suffix('.png')) as im:
            exported_width=im.width/im.info['dpi'][0]
            exported_height=im.height/im.info['dpi'][1]
        fonts=sorted({round(t.get_fontsize(),3) for t in fig.findobj(Text) if t.get_visible() and t.get_text()})
        audit={'figure':n,'source':str(ROOT/SOURCES[n]),'source_sha256':sha(ROOT/SOURCES[n]),
            'original':str(original),'original_sha256':sha(original),
            'inputs':[{'path':str(p),'sha256':sha(p)} for p in inputs],
            'font_factor':args.font_factor,'source_base_font_sizes_pt':fonts,
            'effective_base_font_sizes_at_7in_pt':[round(x*7/exported_width,2) for x in fonts],
            'exported_inches':[exported_width,exported_height],
            'baseline_comparison':comparison,'allowed_changes':changes,
            'scientific_artist_geometry_and_styles_unchanged':True,
            'scientific_signature':scientific_after,
            'outputs':[{'path':str(stem.with_suffix(ext)),'sha256':sha(stem.with_suffix(ext))} for ext in ['.png','.pdf']]}
        with stem.with_suffix('.json').open('x') as stream:
            json.dump(audit,stream,indent=2);stream.write('\n')
        plt.close(fig)
        print(json.dumps({k:audit[k] for k in ['figure','baseline_comparison','exported_inches','source_base_font_sizes_pt','effective_base_font_sizes_at_7in_pt']}),flush=True)


if __name__=='__main__':
    main()
