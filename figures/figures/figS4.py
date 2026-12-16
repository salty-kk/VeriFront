"""Supplementary Fig. S4 - simple baselines, decision-time predictors and annotation agreement.

Requires raw_sources/core_count_reanalysis_2026_11_06/arm_counts.csv (step annotations) and analysis/predboot.py output.
"""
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
# ======================= Fig S4: baselines and annotation agreement
P=pd.read_csv(OUT_TAB/'predboot.csv')
# NOTE: panel a RMSE values are fixed constants copied from the held-out evaluations (Fig. 3b, Supplementary Table S4);
# they are not recomputed here. The interaction and partially pooled models are not part of analysis/core.py.
RM=[('Zero effect',24.34,24.34),('Substitute mean',25.08,25.89),('Decision-time',25.54,26.55),('Stage',25.71,26.64),('Additive',25.84,26.87),('Interaction',27.19,27.28),('Partial pooling',27.22,27.53)]
S=Source('FigS4'); fig=new_fig(58,160)
ax=ax_mm(fig,25,9,36,40)
for i,(lab,t,r) in enumerate(RM):
    ax.plot([t,r],[i,i],color='#BBBBBB',lw=0.8); ax.plot(t,i,'o',color='#333333',ms=3); ax.plot(r,i,'o',mfc='white',mec='#333333',ms=3)
    S.add('a',lab,t,series='task held out',unit='RMSE pp'); S.add('a',lab,r,series='repository held out',unit='RMSE pp')
ax.axhspan(2.5,6.6,color='#F5F5F5',zorder=0,lw=0)
ax.set_yticks(range(7),[l for l,_,_ in RM]); ax.set_ylim(6.6,-0.6); clean_cat_axis(ax,'y'); ax.set_xlim(23.8,28); minor(ax,y=False)
ax.set_xlabel('Task-balanced RMSE (pp)')
ax.legend([Line2D([],[],ls='',marker='o',color='#333333',ms=3),Line2D([],[],ls='',marker='o',mfc='white',mec='#333333',ms=3)],['Task held out','Repository held out'],loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,borderaxespad=0.1)
letter_at(fig,1,2,'a')
ax=ax_mm(fig,78,9,40,40); zero_line(ax,'y')
VAR=[('additive','Additive',COL['ochre']),('pos','Decision-\ntime',COL['teal']),('armmean','Substitute\nmean',COL['purple']),('zero','Zero\neffect','#555555')]
for i,(k,lab,c) in enumerate(VAR):
    d=100*(P[k]-P['stage']); parts=ax.violinplot(d,[i],widths=0.7,showextrema=False)
    for b in parts['bodies']: b.set_facecolor(c); b.set_alpha(0.3); b.set_edgecolor('none')
    lo,md,hi=np.percentile(d,[2.5,50,97.5]); ax.plot([i,i],[lo,hi],color=c,lw=0.9); ax.plot(i,md,'o',color='white',mec=c,ms=3)
    ax.text(i,hi+0.4,f'{100*np.mean(d>0):.0f}%',ha='center',fontsize=4.6,color=c)
    S.add('b',lab.replace('\n',' '),md,lower=lo,upper=hi,n=200,unit='pp',note=f'RMSE minus stage RMSE; complete-refit task-and-run bootstrap; worse than stage in {100*np.mean(d>0):.0f}% of replicates')
ax.set_xticks(range(4),[l for _,l,_ in VAR],fontsize=5); clean_cat_axis(ax,'x'); ax.set_ylabel('RMSE change from stage (pp)'); ax.set_ylim(-8,5); minor(ax,x=False)
letter_at(fig,64,2,'b')
ax=ax_mm(fig,132,9,26,40)
from core import A
s=A.drop_duplicates('key'); FS=['F1','F2','F3','F4','F5','F6']
v=[int((s[f]%1!=0).sum()) for f in FS]
ax.barh(range(6),v,color='#9DB9D4',height=0.65)
for i,x in enumerate(v):
    ax.text(x+0.3,i,f'{x}/22',va='center',fontsize=4.8); S.add('c',FS[i],x,n=22,unit='states with adjacent disagreement',status='observed',note='merged half-level score')
ax.set_yticks(range(6),FS); ax.set_ylim(5.6,-0.6); clean_cat_axis(ax,'y'); ax.set_xlim(0,22); ax.set_xlabel('States with split scores'); minor(ax,y=False)
letter_at(fig,122,2,'c')
save(fig,OUT_FIG/'FigS4'); S.save(OUT_SRC/'FigS4.csv')

