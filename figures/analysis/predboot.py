"""Complete-refit task-and-run bootstrap of prediction RMSE (200 replicates, seed 20261106; Fig. 3c, Supplementary Fig. S4b).

Requires raw_sources/core_count_reanalysis_2026_11_06/arm_counts.csv (step annotations). Output: outputs/intermediate/predboot.csv.
"""
import numpy as np, pandas as pd
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import OUT_TAB
from core import A, fit_predict, P
rng=np.random.default_rng(20261106)
def contrasts(df,phat):
    out=[]
    for (tc,key),g in df.groupby(['tcopy','key']):
        pf=phat[g.index[g.armc=='F'][0]]
        for m in ['Mini','DS']:
            i=g.index[g.armc==m][0]; out.append((tc,g.task.iloc[0],key,m,phat[i]-pf))
    return pd.DataFrame(out,columns=['tcopy','task','key','model','val'])
def rmse(pred,obs):
    m=pred.merge(obs,on=['tcopy','task','key','model'],suffixes=('_p','_o'))
    m['se']=(m.val_p-m.val_o)**2
    return np.sqrt(m.groupby('tcopy').se.mean().mean())
def evaluate(df):
    obs=contrasts(df,df.k/df.n); res={}
    for spec in ['stage','additive','pos']:
        pr=[]
        for t in df.task.unique():
            te=df[df.task==t]; tr=df[df.task!=t]
            pr.append(contrasts(te,fit_predict(tr,te,spec)))
        res[spec]=rmse(pd.concat(pr),obs)
    z=obs.copy(); z['val']=0.0; res['zero']=rmse(z,obs)
    pr=[]
    for t in df.task.unique():
        te=obs[obs.task==t].copy(); tr=obs[obs.task!=t]
        mm=tr.groupby(['model','tcopy']).val.mean().groupby('model').mean(); te['val']=te.model.map(mm); pr.append(te)
    res['armmean']=rmse(pd.concat(pr),obs)
    return res
base=A.copy(); base['tcopy']=base.task
print({k:round(100*v,2) for k,v in evaluate(base).items()})
tasks=sorted(A.task.unique()); rec=[]
for b in range(200):
    while True:
        ts=rng.choice(tasks,len(tasks),replace=True)
        if len(set(ts))>1: break
    parts=[]
    for j,t in enumerate(ts):
        g=A[A.task==t].copy(); g['tcopy']=j
        g['k']=rng.binomial(g.n.values.astype(int),(g.k/g.n).values)
        parts.append(g)
    df=pd.concat(parts,ignore_index=True)
    r=evaluate(df); r['rep']=b; rec.append(r)
R=pd.DataFrame(rec); R.to_csv(OUT_TAB/'predboot.csv',index=False)
for c in ['additive','pos','zero','armmean']:
    d=100*(R[c]-R['stage']); print(c,'median',round(d.median(),2),'CI',np.round(d.quantile([.025,.975]).values,2),'P(worse)',round((d>0).mean(),3))
