"""Restyle S05 using unchanged archived heatmap pixels, not recovered data.

The user explicitly chose this scope on 2026-12-15 after being informed that
the six numerical matrices and Riboflavin ordering are absent locally.
All outputs are new files. No numerical correlations are inferred from colors.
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
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='pre_s05_mpl_'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.text import Text
from matplotlib.textpath import TextPath
import numpy as np
import PIL
from PIL import Image
HERE = REPO_ROOT / 'data/figures/supp05'
SOURCE = REPO_ROOT / 'data/figures/supp05/Six_design_correlation_heatmaps_restored_codex_v01.png'
SOURCE_SHA = '2715b2a4f4194e17c81a8ce9920c01c334693dd3c6f8959137a7235d293c009e'
ARCHIVE_CODE = REPO_ROOT / 'figures/_helpers/correlation_heatmaps.py'
SIZE = (7.0, 4.7)
PANELS = [('a', 'A1/A2', 600, (107, 306, 1218, 1189)), ('b', 'Gasoline', 401, (1443, 306, 2555, 1189)), ('c', 'Riboflavin', 4088, (2780, 306, 3892, 1189)), ('d', 'Ames Housing', 276, (107, 1493, 1218, 2375)), ('e', 'Concrete', 53, (1443, 1493, 2555, 2375)), ('f', 'Bike Sharing', 81, (2780, 1493, 3892, 2375))]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 9.0, 'axes.labelsize': 9.5, 'axes.titlesize': 10.0, 'axes.titleweight': 'regular', 'xtick.labelsize': 9.0, 'ytick.labelsize': 9.0, 'legend.fontsize': 10.0, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'image.composite_image': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False, 'savefig.bbox': None})

def audit_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    records = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        b = text.get_window_extent(renderer)
        if not b.width or not b.height:
            continue
        records.append(dict(text=text.get_text(), fontsize_pt=text.get_fontsize(), weight=text.get_fontweight(), bounds_px=list(b.extents), outside_canvas=bool(b.x0 < 0 or b.y0 < 0 or b.x1 > fig.bbox.x1 or (b.y1 > fig.bbox.y1))))
    overlaps = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            dx = min(a['bounds_px'][2], b['bounds_px'][2]) - max(a['bounds_px'][0], b['bounds_px'][0])
            dy = min(a['bounds_px'][3], b['bounds_px'][3]) - max(a['bounds_px'][1], b['bounds_px'][1])
            if dx > 0.5 and dy > 0.5:
                overlaps.append([a['text'], b['text']])
    assert not overlaps, overlaps
    assert not any((t['outside_canvas'] for t in records))
    return dict(text=records, overlaps=overlaps, text_outside_canvas=[])

def build(out):
    assert sha(SOURCE) == SOURCE_SHA
    source = Image.open(SOURCE)
    assert source.size == (3922, 2463)
    assert source.getchannel('A').getextrema() == (255, 255)
    fig = plt.figure(figsize=SIZE, dpi=150)
    records = []
    for i, (letter, dataset, n, box) in enumerate(PANELS):
        crop = source.crop(box).convert('RGB')
        crop_path = out / f'archived_panel_{letter}_pixels_v01.png'
        with crop_path.open('xb') as stream:
            crop.save(stream, format='PNG')
        rgb = np.array(crop)
        x, y = ([0.44, 2.78, 5.12][i % 3], [2.43, 0.42][i // 3])
        width, height = (1.84, 1.46)
        ax = fig.add_axes([x / SIZE[0], y / SIZE[1], width / SIZE[0], height / SIZE[1]])
        artist = ax.imshow(rgb, origin='upper', aspect='auto', interpolation='none', resample=False, extent=(0, 1, 1, 0))
        np.testing.assert_array_equal(artist.get_array(), rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('Predictor index', labelpad=3.0, fontsize=9.5)
        ax.set_ylabel('Predictor index', labelpad=3.0, fontsize=9.5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        fig.text((x - 0.16) / SIZE[0], (y + height + 0.12) / SIZE[1], f'({letter})', fontsize=11.0, fontweight='bold', va='center', ha='left')
        records.append(dict(letter=letter, dataset=dataset, N=n, crop_box=list(box), path=str(crop_path), sha256=sha(crop_path), pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), size_pixels=list(crop.size), axes_inches=[x, y, width, height], native_resolution_dpi=[crop.width / width, crop.height / height], interpolation='none', original_overlays_preserved=True))
    old_bar = np.asarray(source)[100, 832:2959, :3].astype(int)
    palette = np.round(plt.get_cmap('coolwarm')(np.linspace(0, 1, 256))[:, :3] * 255).astype(int)
    distance = np.abs(old_bar[:, None, :] - palette[None, :, :]).max(axis=2).min(axis=1)
    assert distance.max() <= 1, int(distance.max())
    color_ax = fig.add_axes([1.3 / SIZE[0], 4.3 / SIZE[1], 4.4 / SIZE[0], 0.105 / SIZE[1]])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1.0, 1.0), cmap='coolwarm'), cax=color_ax, orientation='horizontal', ticks=np.linspace(-1, 1, 9))
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(length=2.0, width=0.5, pad=2.0, labelsize=9.0)
    cb.set_label('Pearson correlation', fontsize=9.5, labelpad=5.0)
    cb.ax.xaxis.set_label_position('top')
    return (fig, records, int(distance.max()))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    args = parser.parse_args()
    out = Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    style()
    fig, panels, color_error = build(out)
    layout = audit_layout(fig)
    write_json(out / 'layout_audit_v01.json', layout)
    stem = out / f'FigureS05_archived_heatmaps_PRE_v{args.version:02d}'
    for ext in ['png', 'pdf']:
        kw = dict(dpi=600)
        if ext == 'pdf':
            kw['metadata'] = dict(Title='Figure S5 - predictor correlation heatmaps', Subject='Archived heatmap artwork preserved; typography restyled. Numerical matrices unavailable.')
        with stem.with_suffix(f'.{ext}').open('xb') as stream:
            fig.savefig(stream, format=ext, facecolor='white', **kw)
    font = FontProperties(family='DejaVu Sans', size=9.0)
    glyph_mm = min((TextPath((0, 0), c, prop=font).get_extents().height for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')) * 25.4 / 72
    report = dict(command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], script_sha256=sha(__file__), size_inches=list(SIZE), png_dpi=600, scope='Artwork restyle authorized by user; no regeneration or numerical validation of correlations.', limitation='PDF has six native-resolution raster heatmaps and vector text, spines and colorbar. Numerical correlation matrices and original Riboflavin permutation are missing locally.', source=dict(path=str(SOURCE), sha256=sha(SOURCE)), recovered_historical_code=dict(path=str(ARCHIVE_CODE), sha256=sha(ARCHIVE_CODE)), environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__, pillow=PIL.__version__), font_file=findfont(font), font_file_sha256=sha(findfont(font)), typography_pt=dict(ticks=9.0, axis_labels=9.5, panel_letters=11.0), minimum_capital_or_numeral_height_mm=glyph_mm, axes_tick_width_pt=0.5, tick_length_pt=2.0, tick_label_pad_pt=2.0, panels=panels, colorbar=dict(cmap='coolwarm', vmin=-1.0, vmax=1.0, archived_palette_max_rgb_difference=color_error), uncertainty='Not applicable. Archived signed-correlation heatmaps have no uncertainty intervals.', changes=['Canvas 7.0 by 4.7 inches, unchanged by export', 'Native-resolution archived heatmap pixels preserved in PDF', 'Dataset names and feature counts moved to caption, bare panel letters', 'New vector axes and colorbar, embedded DejaVu Sans TrueType fonts', 'No new inference of correlations, predictor order or uncertainty'], text_overlaps=layout['overlaps'], text_outside_canvas=layout['text_outside_canvas'], outputs={ext: dict(path=str(stem.with_suffix('.' + ext)), sha256=sha(stem.with_suffix('.' + ext))) for ext in ['png', 'pdf']})
    write_json(out / 'plot_provenance_v01.json', report)
    plt.close(fig)
    print(json.dumps(dict(size_inches=SIZE, panels=6, overlaps=layout['overlaps'], archived_colorbar_max_rgb_difference=color_error, scope=report['scope']), indent=2))
if __name__ == '__main__':
    main()
