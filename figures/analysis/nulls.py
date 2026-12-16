"""Equal-effect null for between-state variance and top-four damage concentration (20,000 draws, seed 7)."""
import numpy as np
from pathlib import Path
exec(open(Path(__file__).resolve().parent/'unc.py',encoding='utf-8').read().split("obs=stats(")[0])
obs=stats(kM/nM-kF/nF,kD/nD-kF/nF,W.task.values)
w=1/(len(tasks)*W.groupby('task').key.transform('count').values)
rng=np.random.default_rng(7)
def wvar(d):
    m=np.sum(w*d)/w.sum(); return np.sum(w*(d-m)**2)/w.sum()
pF0=kF/nF
for nm,(k,n) in (('Mini',(kM,nM)),('DS',(kD,nD))):
    mu=obs['mean_'+nm]; p=np.clip(pF0+mu,0,1)
    o=wvar(k/n-kF/nF); vs=[];cs=[]
    for b in range(20000):
        d=rng.binomial(n,p)/n-rng.binomial(nF,pF0)/nF
        vs.append(wvar(d)); dam=w*np.maximum(0,-d)
        if dam.sum()>0: cs.append(np.sort(dam)[::-1][:4].sum()/dam.sum())
    vs=np.array(vs); cs=np.array(cs)
    print(nm,'var obs',round(o,4),'null med',round(np.median(vs),4),'P',np.mean(vs>=o).round(3),
          '| top4 obs',round(obs['top4_'+nm],3),'null',np.round(np.percentile(cs,[2.5,50,97.5]),3),'P',np.mean(cs>=obs['top4_'+nm]).round(3))
