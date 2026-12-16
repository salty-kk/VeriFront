"""Supplementary Fig. S8 - additional retrospective allocation resources.

Re-plots from the submitted Source Data (plotting/FigS8.csv). The per-state token, wall-time and call records behind
these values belong to the archived retrospective allocation records (not in this package); see README.
"""
# Computed panel-b means are dropped on input and recomputed by the plotting code.
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'analysis'))
import numpy as np, pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
from nmi_style import *
from paths import SRC, OUT_FIG, OUT_TAB, OUT_SRC
AN = HERE.parent / 'analysis'
# ======================= Fig S8: retrospective resources (old Fig. S5, panel b repaired)
d=pd.read_csv(SRC/'FigS8.csv',encoding='utf-8-sig')
d=d[~((d.panel=='b')&(d.status=='computed'))]; S=Source('FigS8'); fig=new_fig(98,160)
pol=list(dict.fromkeys(d[d.panel=='a'].label)); NM={'Joint resource':'Joint router','Stage':'Stage router','Additive':'Additive router','Interaction':'Interaction router'}
ax=ax_mm(fig,13,9,58,30); a=d[d.panel=='a']
for i,p in enumerate(pol):
    g=a[a.label==p].set_index('series').value
    ax.bar(i,g['frontier prompt tokens']/1e3,color=COL['navy'],width=0.66,label='Frontier prompt' if i==0 else None)
    ax.bar(i,g['substitute prompt tokens']/1e3,bottom=g['frontier prompt tokens']/1e3,color=COL['lightblue'],width=0.66,label='Substitute prompt' if i==0 else None)
    ax.plot(i,g['completion tokens']/1e2,'D',color=COL['ochre'],ms=2.8,label='Completion (×100)' if i==0 else None)
    for k,v in g.items(): S.add('a',NM.get(p,p),v,series=k,unit='tokens per state',status='observed')
ax.set_xticks(range(len(pol)),[NM.get(p,p) for p in pol],rotation=40,ha='right',fontsize=5); ax.set_ylabel('Tokens per state (×10$^3$)'); ax.set_ylim(0,35); minor(ax,x=False)
ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,borderaxespad=0.1,handlelength=0.9,fontsize=4.6); letter_at(fig,1,2,'a')
ax=ax_mm(fig,98,9,60,30); b=d[d.panel=='b']; rng2=np.random.default_rng(1)
for i,p in enumerate(pol):
    g=b[b.label==p]; m=g.value.mean()
    ax.bar(i,m,color='#C9D6E3',width=0.66); ax.scatter(i+rng2.uniform(-0.18,0.18,len(g)),g.value,s=3,color=COL['navy'],zorder=3,lw=0)
    ax.text(i,m+12,f'{m:.0f}',ha='center',fontsize=4.6)
    S.add('b',NM.get(p,p),m,series='mean across tasks',n=len(g),unit='s per state',status='computed')
    for _,r in g.iterrows(): S.add('b',NM.get(p,p),r.value,series=r.series,unit='s per state',status='observed')
ax.set_xticks(range(len(pol)),[NM.get(p,p) for p in pol],rotation=40,ha='right',fontsize=5); ax.set_ylabel('Wall time per state (s)'); ax.set_ylim(0,480); minor(ax,x=False)
letter_at(fig,82,2,'b')
ax=ax_mm(fig,28,62,52,26); c=d[d.panel=='c']; hp=list(dict.fromkeys(c.label)); tk=list(dict.fromkeys(c.series)); nm=Normalize(0,5)
cm=LinearSegmentedColormap.from_list('bl',['#FFFFFF','#1D3A5A'])
for i,p in enumerate(hp):
    for j,t in enumerate(tk):
        v=c[(c.label==p)&(c.series==t)].value.iloc[0]; ax.add_patch(Rectangle((j,i),1,1,fc=cm(nm(v)),ec='white',lw=0.5))
        ax.text(j+0.5,i+0.5,f'{v:.1f}',ha='center',va='center',fontsize=3.9,color='white' if v>2.6 else '#1A1A1A'); S.add('c',NM.get(p,p),v,series=t,unit='frontier calls per state',status='observed')
ax.set_xlim(0,len(tk)); ax.set_ylim(len(hp),0); ax.set_xticks(np.arange(len(tk))+0.5,[t.replace('task ','') for t in tk],fontsize=5)
ax.set_yticks(np.arange(len(hp))+0.5,[NM.get(p,p) for p in hp],fontsize=5); ax.tick_params(length=0); ax.set_xlabel('Task')
for s_ in ax.spines.values(): s_.set_visible(False)
letter_at(fig,1,56,'c')
ax=ax_mm(fig,98,62,42,26); e=d[d.panel=='d']; CL={'Stage':'#404040','Additive':COL['ochre'],'Interaction':COL['purple'],'Joint (stage)':COL['grey'],'Joint resource':COL['teal'],'Arm prior':COL['Mini']}
for p,cc in CL.items():
    g=e[e.label==p].sort_values('x'); ax.plot(g.x,g.value,'-o',color=cc,ms=2.4,lw=0.8,label={'Joint resource':'Joint router','Joint (stage)':'Joint (stage design)'}.get(p,p))
    for _,r in g.iterrows(): S.add('d',p,r.value,x=r.x,unit='% frontier-call reduction')
ax.set_xticks([0,5,10,20]); ax.set_xlabel('Allowed predicted loss (pp)'); ax.set_ylabel('Frontier-call reduction (%)'); ax.set_ylim(-1,34); minor(ax,x=False)
ax.legend(loc='center left',bbox_to_anchor=(1.02,0.5),fontsize=4.6); letter_at(fig,82,56,'d')
save(fig,OUT_FIG/'FigS8'); S.save(OUT_SRC/'FigS8.csv')
