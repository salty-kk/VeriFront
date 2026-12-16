"""Supplementary Fig. S7 - retrospective allocation across allowed predicted loss.

Re-plots from the submitted Source Data (plotting/FigS7.csv). The retrospective allocation analysis that produced
these values (task-held-out ridge routers, Methods) is not included in this package; see README.
"""
# Source Data panel letters are mapped to the panel keys used by the plotting code below.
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
# ======================= Fig S7: retrospective allocation across thresholds (old Fig. 6c-g)
o=pd.read_csv(SRC/'FigS7.csv',encoding='utf-8-sig')
o['panel']=o.panel.map(dict(a='c',b='d',c='e',d='f',e='g')); S=Source('FigS7'); fig=new_fig(100,160)
FAM=[('Stage','#404040','o'),('Additive',COL['ochre'],'s'),('Interaction',COL['purple'],'^'),('Joint',COL['teal'],'D')]
def thr(g): return g.series.str.extract(r'([\d.]+)')[0].astype(float)*100
ax=ax_mm(fig,13,9,36,32); zero_line(ax,'y'); c_=o[o.panel=='c']
for i,(lab,c,mk) in enumerate(FAM):
    g=c_[c_.label==lab].copy(); g['t']=thr(g); g=g.sort_values('t'); x=g.t+(i-1.5)*0.9
    ax.errorbar(x,g.value,yerr=[g.value-g.lower,g.upper-g.value],fmt='-'+mk,color=c,ms=2.6,lw=0.8,elinewidth=0.6,capsize=1.2,label=lab)
    for _,r in g.iterrows(): S.add('a',lab,r.value,series=r.series,x=r.t,lower=r.lower,upper=r.upper,n=9,unit='pp')
ax.set_xticks([0,5,10,20]); ax.set_xlim(-2.5,22.5); ax.set_ylim(-26,8); minor(ax,x=False); ax.set_xlabel('Allowed predicted loss (pp)'); ax.set_ylabel('Success − frontier (pp)')
ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=4,borderaxespad=0.1,columnspacing=0.5,handletextpad=0.2,fontsize=4.6); letter_at(fig,1,2,'a')
ax=ax_mm(fig,66,9,36,32); zero_line(ax,'y'); d_=o[o.panel=='d']
for i,(lab,c,mk) in enumerate(FAM+[('Joint (stage design)',COL['grey'],'v')]):
    g=d_[d_.label==lab].copy(); g['t']=thr(g); g=g.sort_values('t'); x=g.t+(i-2)*0.8
    ax.errorbar(x,g.value,yerr=[g.value-g.lower,g.upper-g.value],fmt='-'+mk,color=c,mfc='white',ms=2.6,lw=0.8,elinewidth=0.6,capsize=1.2,label=lab if 'stage' in lab else None)
    for _,r in g.iterrows(): S.add('b',lab,r.value,series=r.series,x=r.t,lower=r.lower,upper=r.upper,n=9,unit='pp',note='policy minus allocation with matched per-task model counts')
ax.set_xticks([0,5,10,20]); ax.set_xlim(-2.5,22.5); ax.set_ylim(-6,11); minor(ax,x=False); ax.set_xlabel('Allowed predicted loss (pp)'); ax.set_ylabel('Success − matched allocation (pp)')
ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.0),borderaxespad=0.1,fontsize=4.6); letter_at(fig,54,2,'b')
ax=ax_mm(fig,120,9,38,32); e_=o[o.panel=='e']
for lab,c,mk in FAM:
    for ser,ls,mf in [('delegated decisions','-',c),('initial saving absorbed by continuation','--','white')]:
        g=e_[(e_.label==lab)&(e_.series==ser)].sort_values('x'); ax.plot(g.x,g.value,ls,marker=mk,color=c,mfc=mf,ms=2.6,lw=0.8)
        for _,r in g.iterrows(): S.add('c',lab,r.value,series=ser,x=r.x,unit='%')
zero_line(ax,'y'); ax.set_xticks([0,5,10,20]); ax.set_xlim(-1.5,21.5); ax.set_ylim(-25,105); minor(ax,x=False)
ax.set_xlabel('Allowed predicted loss (pp)'); ax.set_ylabel('Share of decisions or saving (%)')
ax.legend([Line2D([],[],color='#404040',marker='o',ms=2.6),Line2D([],[],color='#404040',ls='--',marker='o',mfc='white',ms=2.6)],['Delegated decisions','Saving absorbed'],loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,borderaxespad=0.1,fontsize=4.6)
letter_at(fig,106,2,'c')
ax=ax_mm(fig,28,58,40,32); f_=o[o.panel=='f']
pols=['Stage router','Joint router','Static rule','Always Mini']; MEAS=[('Frontier calls',COL['navy']),('Prompt tokens',COL['lightblue']),('Completion tokens',COL['ochre'])]
for i,p in enumerate(pols):
    for j,(m,c) in enumerate(MEAS):
        v=f_[(f_.label==p)&(f_.series==m)].value.iloc[0]; ax.barh(i+(j-1)*0.26,v,height=0.24,color=c,label=m if i==0 else None); S.add('d',p,v,series=m,unit='% reduction vs frontier')
ax.set_yticks(range(4),pols); ax.set_ylim(3.6,-0.6); clean_cat_axis(ax,'y'); ax.set_xlim(0,50); minor(ax,y=False); ax.set_xlabel('Reduction relative to frontier (%)')
ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,borderaxespad=0.1,handlelength=0.9,fontsize=4.6,columnspacing=0.5); letter_at(fig,1,51,'d')
ax=ax_mm(fig,100,58,52,30); g_=o[o.panel=='g']; hp=list(dict.fromkeys(g_.label)); tasks=list(dict.fromkeys(g_.series)); nm=Normalize(-40,40)
for i,p in enumerate(hp):
    vals=[]
    for j,t in enumerate(tasks):
        v=g_[(g_.label==p)&(g_.series==t)].value.iloc[0]; vals.append(v)
        ax.add_patch(Rectangle((j,i),1,1,fc=DIV(nm(v)),ec='white',lw=0.6))
        if abs(v)>=0.5: ax.text(j+0.5,i+0.5,pm(v,'{:+.0f}'),ha='center',va='center',fontsize=4.3,color='white' if abs(v)>25 else '#1A1A1A')
        S.add('e',p,v,series=t,unit='pp')
    ax.text(len(tasks)+0.15,i+0.5,pm(np.mean(vals)),va='center',fontsize=4.6)
ax.text(len(tasks)+0.15,-0.2,'Mean',fontsize=4.6,va='bottom'); ax.set_xlim(0,len(tasks)); ax.set_ylim(len(hp),0)
ax.set_xticks(np.arange(len(tasks))+0.5,[t.replace('task ','') for t in tasks],fontsize=5); ax.set_yticks(np.arange(len(hp))+0.5,hp,fontsize=5); ax.tick_params(length=0); ax.set_xlabel('Task')
for s_ in ax.spines.values(): s_.set_visible(False)
letter_at(fig,72,51,'e')
save(fig,OUT_FIG/'FigS7'); S.save(OUT_SRC/'FigS7.csv')

