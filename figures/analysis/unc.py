"""Uncertainty, selection-sensitivity and heterogeneity analyses of the primary cohort (Fig. 2, Supplementary Fig. S2).

Outputs to outputs/intermediate/: boot_fig2.csv, conc_sens.csv, loto_fig2.csv.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import OUT_TAB
from cohort import A
rng=np.random.default_rng(20261214)
# wide table per state
W=A.pivot_table(index=['task','key'],columns='armc',values=['n','k']).reset_index()
W.columns=['task','key']+[f'{a}_{b}' for a,b in W.columns[2:]]
tasks=np.array(sorted(W.task.unique()))
idx_by_task={t:np.where(W.task.values==t)[0] for t in tasks}
nF,nM,nD=[x.astype(int) for x in (W.n_F.values,W.n_Mini.values,W.n_DS.values)]
kF,kM,kD=[x.astype(int) for x in (W.k_F.values,W.k_Mini.values,W.k_DS.values)]

def stats(dM,dD,task_ids):
    # task-balanced weights
    tid=np.asarray(task_ids)
    ut,inv,cnt=np.unique(tid,return_inverse=True,return_counts=True)
    # weight per state = 1/(T*H_t) where task copies counted separately via task_ids labels
    w=1/(len(ut)*cnt[inv])
    out={}
    for nm,d in (('Mini',dM),('DS',dD)):
        out['mean_'+nm]=np.sum(w*d)
        dam=w*np.maximum(0,-d); tot=dam.sum()
        out['top4_'+nm]=np.sort(dam)[::-1][:4].sum()/tot if tot>0 else np.nan
    out['rho']=spearmanr(dM,dD).statistic
    return out

obs=stats(kM/nM-kF/nF,kD/nD-kF/nF,W.task.values)
print('observed',{k:round(v,4) for k,v in obs.items()})

B=10000; rec=[]
for b in range(B):
    ts=rng.choice(tasks,len(tasks),replace=True)
    ii=[];lab=[]
    for j,t in enumerate(ts):
        ii+=list(idx_by_task[t]); lab+=[j]*len(idx_by_task[t])
    ii=np.array(ii)
    pF=rng.binomial(nF[ii],kF[ii]/nF[ii])/nF[ii]
    pM=rng.binomial(nM[ii],kM[ii]/nM[ii])/nM[ii]
    pD=rng.binomial(nD[ii],kD[ii]/nD[ii])/nD[ii]
    with np.errstate(all='ignore'):
        rec.append(stats(pM-pF,pD-pF,lab))
R=pd.DataFrame(rec)
q=R.quantile([0.025,0.5,0.975]).T
print(q.round(4))
R.to_csv(OUT_TAB/'boot_fig2.csv',index=False)

# selection-corrected concentration (cross-fit) and in-sample, posterior predictive
def jeff(k,n,size=None): return rng.beta(k+0.5,n-k+0.5,size)
w=1/(len(tasks)*W.groupby('task').key.transform('count').values)
cf={'Mini':[],'DS':[]}; ins={'Mini':[],'DS':[]}
for b in range(10000):
    pF=jeff(kF,nF); 
    for nm,(k,n) in (('Mini',(kM,nM)),('DS',(kD,nD))):
        p=jeff(k,n)
        r1=rng.binomial(n,p)/n-rng.binomial(nF,pF)/nF
        r2=rng.binomial(n,p)/n-rng.binomial(nF,pF)/nF
        d1=w*np.maximum(0,-r1); d2=w*np.maximum(0,-r2)
        if d2.sum()==0: continue
        top=np.argsort(-d1,kind='stable')[:4]
        cf[nm].append(d2[top].sum()/d2.sum())
        ins[nm].append(np.sort(d2)[::-1][:4].sum()/d2.sum())
for nm in cf:
    print(nm,'insample',np.round(np.percentile(ins[nm],[2.5,50,97.5]),3),'crossfit',np.round(np.percentile(cf[nm],[2.5,50,97.5]),3))
# null: homogeneous effect equal to task-balanced mean
nullr={'Mini':[],'DS':[]}
for b in range(10000):
    for nm,(n,mu) in (('Mini',(nM,obs['mean_Mini'])),('DS',(nD,obs['mean_DS']))):
        pF=jeff(kF,nF); p=np.clip(pF+mu,0,1)
        d=rng.binomial(n,p)/n-rng.binomial(nF,pF)/nF
        dam=w*np.maximum(0,-d)
        if dam.sum()==0: continue
        nullr[nm].append(np.sort(dam)[::-1][:4].sum()/dam.sum())
for nm in nullr:
    a=np.array(nullr[nm]); print(nm,'null top4',np.round(np.percentile(a,[2.5,50,97.5]),3),'P(null>=obs)',np.mean(a>=obs['top4_'+nm]).round(3))
pd.DataFrame({k:pd.Series(v) for k,v in {**{'cf_'+k:v for k,v in cf.items()},**{'ins_'+k:v for k,v in ins.items()},**{'null_'+k:v for k,v in nullr.items()}}.items()}).to_csv(OUT_TAB/'conc_sens.csv',index=False)
# leave-one-task-out
lo=[]
for t in tasks:
    m=W.task.values!=t
    s=stats((kM/nM-kF/nF)[m],(kD/nD-kF/nF)[m],W.task.values[m]); s['drop']=t; lo.append(s)
L=pd.DataFrame(lo); print(L.round(3)); L.to_csv(OUT_TAB/'loto_fig2.csv',index=False)

# heterogeneity test: weighted variance of state effects vs homogeneous null
def wvar(d):
    m=np.sum(w*d)/w.sum(); return np.sum(w*(d-m)**2)/w.sum()
for nm,(k,n) in (('Mini',(kM,nM)),('DS',(kD,nD))):
    o=wvar(k/n-kF/nF); mu=obs['mean_'+nm]; s=[]
    for b in range(10000):
        pF=jeff(kF,nF); p=np.clip(pF+mu,0,1)
        s.append(wvar(rng.binomial(n,p)/n-rng.binomial(nF,pF)/nF))
    s=np.array(s); print(nm,'het var obs',round(o,4),'null med',round(np.median(s),4),'P',np.mean(s>=o).round(4))
# posterior probability of negative effect per state
for nm,(k,n) in (('Mini',(kM,nM)),('DS',(kD,nD))):
    pr=np.mean([(jeff(k,n)-jeff(kF,nF))<0 for _ in range(4000)],axis=0)
    print(nm,'states with P(Delta<0)>0.95:',np.sum(pr>0.95),'>0.9:',np.sum(pr>0.9), np.round(np.sort(pr)[::-1][:5],3))
