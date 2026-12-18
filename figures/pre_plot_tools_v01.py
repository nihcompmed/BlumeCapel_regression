"""Versioned export and styling helpers for supplementary Figures S15-S18."""
from pathlib import Path
import os
import hashlib
import json
import platform
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd

COLORS={'BC':'#1f77b4','VG':'#9467bd','LASSO':'#ff7f0e','SCAD':'#d62728','MCP':'#2ca02c'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':9,
        'axes.labelsize':9.5,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':10,
        'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,
        'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2,
        'pdf.fonttype':42,'ps.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white',
        'path.simplify':False,'axes.spines.top':False,'axes.spines.right':False})


def add_panel(fig,box,xlim,ylim,xticks,yticks=None):
    width,height=fig.get_size_inches()
    ax=fig.add_axes(np.array(box)/np.array([width,height,width,height]))
    ax.set(xlim=xlim,ylim=ylim,xticks=xticks)
    if yticks is not None:ax.set_yticks(yticks)
    ax.grid(True,color='#d7d7d7',linewidth=.35,alpha=.7);ax.set_axisbelow(True)
    ax.get_xticklabels()[0].set_ha('left');ax.get_xticklabels()[-1].set_ha('right')
    return ax


def curve(ax,x,y,error,label,color,records,panel,key,alpha=1.):
    x=np.array(x,dtype=float);y=np.array(y,dtype=float)
    if error is not None:
        error=np.array(error,dtype=float)
        if np.all(~np.isfinite(error)):error=None
    container=ax.errorbar(x,y,yerr=error,color=color,linewidth=.75,linestyle='-',marker=None,
                         elinewidth=.55,capsize=1.2,capthick=.55,label=label,alpha=alpha)
    records.append(dict(panel=panel,key=key,label=label,color=color,x=x.tolist(),y=y.tolist(),
                        sem=None if error is None else error.tolist(),linewidth=.75,alpha=alpha,
                        linestyle='solid',marker='None'))
    return container.lines[0]


def legend(fig,handles,labels,ncol,anchor):
    obj=fig.legend(handles,labels,ncol=ncol,loc='upper center',bbox_to_anchor=anchor,
                   frameon=False,handlelength=1.8,columnspacing=1.2,handletextpad=.6,borderaxespad=0)
    for h in obj.legend_handles:h.set_linewidth(.9)
    return obj


def finish(fig,folder,number,version,script,inputs,panels,curves,caption,extra):
    out=Path(os.environ['BC_FIGURE_OUTPUT'])
    out.mkdir(exist_ok=False)
    stem=f'FigureS{number:02d}_PRE_style_v{version:02d}'
    fig.canvas.draw();renderer=fig.canvas.get_renderer();records=[];boxes=[];overlaps=[];clipped=[]
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():continue
        b=t.get_window_extent(renderer)
        records.append(dict(text=t.get_text(),size=t.get_fontsize(),weight=t.get_fontweight(),rotation=t.get_rotation(),bbox=list(b.extents)))
        if b.x0<0 or b.y0<0 or b.x1>fig.bbox.width or b.y1>fig.bbox.height:clipped.append(t.get_text())
        boxes.append((t.get_text(),b))
    for i,(a,b) in enumerate(boxes):
        for c,d in boxes[i+1:]:
            if min(b.x1,d.x1)-max(b.x0,d.x0)>1 and min(b.y1,d.y1)-max(b.y0,d.y0)>1:overlaps.append([a,c])
    (out/'layout_check_v01.json').write_text(json.dumps(dict(overlaps=overlaps,clipped=clipped),indent=2))
    assert not overlaps and not clipped,(overlaps,clipped)
    fig.savefig(out/f'{stem}.png',dpi=600,facecolor='white',transparent=False)
    fig.savefig(out/f'{stem}.pdf',facecolor='white',transparent=False)
    size=fig.get_size_inches().tolist();plt.close(fig)
    (out/f'FigureS{number:02d}_include_PRE_style_v01.tex').write_text(caption)
    record=dict(figure=number,command=[sys.executable,'-B',str(Path(script).resolve()),*sys.argv[1:]],
        script_sha256=sha(script),helper=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        inputs=[dict(path=str(Path(p).resolve()),sha256=sha(p)) for p in inputs],
        environment=dict(python=sys.version,matplotlib=mpl.__version__,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform()),
        canvas_inches=size,png_dpi=600,panels=panels,curves=curves,text_records=records,
        text_overlaps=overlaps,clipped_text_count=len(clipped),
        outputs={e:sha(out/f'{stem}.{e}') for e in ['pdf','png']},**extra)
    (out/'plot_provenance_v01.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    print(json.dumps(dict(figure=number,output=str(out),curves=len(curves),canvas_inches=size),indent=2))
    return out
