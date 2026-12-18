from blumecapel.paths import ROOT
SUMMARY = ROOT / "data/figures/main01/A1A2_combined_8x5_Khard_validation_selected_v01_summary.csv"
SUMMARY_SHA = 'f90c9a2ac1d857bda677b0bb5474e6bd29b50700ac7740f7b3b97408cc1ff2e9'
METHODS = ['BC', 'VG', 'Lasso', 'MCP', 'SCAD']
M_VALUES = [10, 20, 30, 40, 50]
COLORS = dict(zip(METHODS, ['#1f77b4', '#9467bd', '#ff7f0e', '#2ca02c', '#d62728']))
LABELS = {'BC': 'BC', 'VG': 'VG', 'Lasso': 'LASSO', 'MCP': 'MCP', 'SCAD': 'SCAD'}
FONTS = {'ticks': 9.0, 'axis_labels': 9.5, 'columns': 10.0, 'legend': 10.0, 'dataset': 11.0}

import json
from matplotlib.text import Text

def write_json(path, content):
    with path.open('x') as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write('\n')

def inspect_text(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox
    items = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        b = t.get_window_extent(renderer)
        if b.width == 0 or b.height == 0:
            continue
        items.append({'text': t.get_text(), 'size_pt': t.get_fontsize(), 'bounds_px': list(b.extents), 'outside_canvas': bool(b.x0 < box.x0 or b.y0 < box.y0 or b.x1 > box.x1 or (b.y1 > box.y1))})
    overlaps = []
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            x = min(a['bounds_px'][2], b['bounds_px'][2]) - max(a['bounds_px'][0], b['bounds_px'][0])
            y = min(a['bounds_px'][3], b['bounds_px'][3]) - max(a['bounds_px'][1], b['bounds_px'][1])
            if x > 0.5 and y > 0.5:
                overlaps.append({'a': a['text'], 'b': b['text'], 'intersection_px': [x, y]})
    return (items, overlaps)

PROVENANCE = ROOT / 'data/figures/main01/A1A2_combined_8x5_Khard_validation_selected_v01_provenance.json'
