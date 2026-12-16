"""Penalized binomial prediction models of substitution effects (Fig. 3b, Supplementary Fig. S4, Table S4).

Implements the stage, additive and decision-time models and the zero and substitute-mean comparators, with task-
and repository-held-out evaluation. The interaction and partially pooled models (Fig. 3) are not in this file.
Requires raw_sources/core_count_reanalysis_2026_11_06/arm_counts.csv.
"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from cohort import load
A=load(require_annotations=True)
A['pos']=A.step_no/12
REPO=dict(zip(A.task,A.repository))
P=['F1','F3','F4','F5','F6']

def design(df, spec):
    cols={}
    for c in ['F','DS','Mini']: cols['arm='+c]=(df.armc==c).astype(float)
    if spec in ('stage','additive','pos','posF2'):
        pass
    if spec in ('stage','additive'):
        for t in sorted(A.step_type.unique()): cols['type='+t]=(df.step_type==t).astype(float)
    cols['pos']=df.pos.astype(float)
    if spec in ('stage','additive','posF2'): cols['F2']=df.F2.astype(float)
    if spec=='additive':
        for p in P: cols[p]=df[p].astype(float)
    return pd.DataFrame(cols,index=df.index)

def fit_predict(tr,te,spec):
    Xtr=design(tr,spec); Xte=design(te,spec)
    keep=Xtr.columns[Xtr.std()>0]; Xtr=Xtr[keep]; Xte=Xte[keep]
    mu=Xtr.mean(); sd=Xtr.std(ddof=0); Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd
    X=np.c_[np.ones(len(Xtr)),Xtr.values]; n=tr.n.values; k=tr.k.values
    lam=np.r_[1e-6,np.ones(X.shape[1]-1)]
    def f(b):
        e=X@b; return np.sum(n*np.logaddexp(0,e)-k*e)+0.5*np.sum(lam*b*b)
    def g(b):
        e=X@b; p=1/(1+np.exp(-e)); return X.T@(n*p-k)+lam*b
    r=minimize(f,np.zeros(X.shape[1]),jac=g,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-11,gtol=1e-6))
    Xt=np.c_[np.ones(len(Xte)),Xte.values]
    return pd.Series(1/(1+np.exp(-(Xt@r.x))),index=te.index)

def contrasts(df,phat):
    out=[]
    for key,g in df.groupby('key'):
        pf=phat[g.index[g.armc=='F'][0]]
        for m in ['Mini','DS']:
            i=g.index[g.armc==m][0]; out.append((g.task.iloc[0],key,m,phat[i]-pf))
    return pd.DataFrame(out,columns=['task','key','model','val'])

def observed(df):
    ph=df.k/df.n; return contrasts(df,ph)

def tb_rmse(pred,obs):
    m=pred.merge(obs,on=['task','key','model'],suffixes=('_p','_o'))
    m['se']=(m.val_p-m.val_o)**2
    return np.sqrt(m.groupby('task').se.mean().mean())

def loto(df,spec,group='task'):
    preds=[]
    groups=df.task if group=='task' else df.task.map(REPO)
    for gv in groups.unique():
        te=df[groups==gv]; tr=df[groups!=gv]
        ph=fit_predict(tr,te,spec); preds.append(contrasts(te,ph))
    return pd.concat(preds)

def loto_simple(df,kind,group='task'):
    obs=observed(df); out=[]
    groups=obs.task if group=='task' else obs.task.map(REPO)
    for gv in groups.unique():
        te=obs[groups==gv].copy(); tr=obs[groups!=gv]
        if kind=='zero': te['val']=0.0
        elif kind=='armmean':
            # task-balanced training mean per substitute
            mm=tr.groupby(['model','task']).val.mean().groupby('model').mean()
            te['val']=te.model.map(mm)
        out.append(te)
    return pd.concat(out)
