"""Supplementary Fig. S2 - uncertainty and selection sensitivity of substitution effects.

Run analysis/unc.py first (writes the bootstrap tables read here). Works with the archived arm counts or with
counts rebuilt from plotting/Fig2.csv (see analysis/cohort.py).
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
# ======================= Fig S2: uncertainty and selection
exec(open(AN / 'unc.py', encoding='utf-8').read().split("obs=stats(")[0])
obs=stats(kM/nM-kF/nF,kD/nD-kF/nF,W.task.values)
R=pd.read_csv(OUT_TAB/'boot_fig2.csv'); CS=pd.read_csv(OUT_TAB/'conc_sens.csv'); L=pd.read_csv(OUT_TAB/'loto_fig2.csv')
w=1/(len(tasks)*W.groupby('task').key.transform('count').values); rng=np.random.default_rng(7); NUL={}
for nm,(k,n) in (('Mini',(kM,nM)),('DS',(kD,nD))):
    p=np.clip(kF/nF+obs['mean_'+nm],0,1); cs=[]
    for b in range(20000):
        d=rng.binomial(n,p)/n-rng.binomial(nF,kF/nF)/nF; dam=w*np.maximum(0,-d)
        if dam.sum()>0: cs.append(np.sort(dam)[::-1][:4].sum()/dam.sum())
    NUL[nm]=np.array(cs)
S=Source('FigS2'); fig=new_fig(62,160); SUB=[('Mini','Mini',COL['Mini']),('DS','DeepSeek',COL['DeepSeek'])]
ax=ax_mm(fig,12,8,30,44); zero_line(ax,'y')
for i,(k,lab,c) in enumerate(SUB):
    v=100*R['mean_'+k].dropna(); parts=ax.violinplot(v,[i],widths=0.7,showextrema=False)
    for b in parts['bodies']: b.set_facecolor(c); b.set_alpha(0.25); b.set_edgecolor('none')
    lo,hi=np.percentile(v,[2.5,97.5]); ax.plot([i,i],[lo,hi],color=c,lw=1.0); ax.plot(i,100*obs['mean_'+k],'o',color=c,ms=3.2)
    ax.text(i,hi+2,f'{pm(100*obs["mean_"+k])}\n[{pm(lo)}, {pm(hi)}]',ha='center',fontsize=4.6,color=c)
    S.add('a',lab,100*obs['mean_'+k],lower=lo,upper=hi,n=10000,unit='pp',note='task-balanced substitution effect; two-level bootstrap (tasks, then runs within arm)')
ax.set_xticks([0,1],['Mini','DeepSeek']); ax.set_xlim(-0.6,1.6); ax.set_ylim(-35,25); ax.set_ylabel('Task-balanced Δ (pp)'); minor(ax,x=False); clean_cat_axis(ax,'x')
letter_at(fig,1,2,'a')
ax=ax_mm(fig,70,8,34,44)
rows=[('Observed',lambda k:100*R['top4_'+k].dropna()),('Cross-fitted',lambda k:100*CS['cf_'+k].dropna()),('Equal-effect null',lambda k:100*NUL[k])]
for j,(k,lab,c) in enumerate(SUB):
    for i,(rl,fn) in enumerate(rows):
        v=fn(k); y=i+(j-0.5)*0.3; lo,md,hi=np.percentile(v,[2.5,50,97.5])
        pt=100*obs['top4_'+k] if i==0 else md
        ax.plot([lo,hi],[y,y],color=c,lw=0.9); ax.plot(pt,y,'o' if i==0 else ('D' if i==1 else 's'),color=c,mfc=c if i<2 else 'white',ms=2.8)
        S.add('b',lab,pt,series=rl,lower=lo,upper=hi,unit='% of task-weighted damage in top four states',note='point = observed share (row 1) or median')
    p=np.mean(NUL[k]>=obs['top4_'+k]); ax.text(106,2+(j-0.5)*0.3,f'P = {p:.2f}',fontsize=4.5,va='center',color=c)
ax.set_yticks(range(3),[r for r,_ in rows]); ax.set_ylim(2.6,-0.6); clean_cat_axis(ax,'y'); ax.set_xlim(0,128); ax.set_xticks([0,25,50,75,100]); minor(ax,y=False)
ax.set_xlabel('Damage share of top four states (%)')
ax.legend([Line2D([],[],color=c,marker='o',ms=2.5,lw=0.9) for _,_,c in SUB],['Mini','DeepSeek'],loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,borderaxespad=0.1)
letter_at(fig,48,2,'b')
ax=ax_mm(fig,113,8,19,44)
v=R.rho.dropna(); ax.hist(v,bins=np.linspace(-0.6,1,33),color='#9DB9D4',ec='none'); ax.axvline(obs['rho'],color=COL['navy'],lw=0.9)
lo,hi=np.percentile(v,[2.5,97.5]); ax.axvspan(lo,hi,color='#DFE8F1',zorder=0); ax.set_xlabel('Spearman ρ, Mini vs DeepSeek'); ax.set_ylabel('Replicates'); minor(ax)
ax.text(0.03,0.97,f'ρ = {obs["rho"]:.2f}\n95% [{pm(lo,"{:+.2f}")}, {pm(hi,"{:+.2f}")}]',transform=ax.transAxes,va='top',fontsize=4.6)
S.add('c','Spearman rho',obs['rho'],lower=lo,upper=hi,n=10000,unit='rho')
letter_at(fig,104,2,'c')
ax=ax_mm(fig,142,8,17,44); zero_line(ax,'x')
for j,(k,lab,c) in enumerate(SUB):
    for i,r in L.iterrows():
        ax.plot(100*r['mean_'+k],i+(j-0.5)*0.3,'o',color=c,ms=2.2)
        S.add('d',lab,100*r['mean_'+k],series=f'task {int(r["drop"])} removed',unit='pp',note=f'top-four share = {100*r["top4_"+k]:.1f}%')
    ax.axvline(100*obs['mean_'+k],color=c,lw=0.5,ls=':')
ax.set_yticks(range(len(L)),[str(int(t)) for t in L['drop']]); ax.set_ylim(len(L)-0.5,-0.6); clean_cat_axis(ax,'y')
ax.set_xlabel('Δ without task (pp)'); ax.set_ylabel('Task removed'); ax.set_xlim(-12,1); minor(ax,y=False)
letter_at(fig,133,2,'d')
save(fig,OUT_FIG/'FigS2'); S.save(OUT_SRC/'FigS2.csv')

