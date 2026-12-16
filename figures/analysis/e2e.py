"""Prospective end-to-end experiment: outcome rates, task-cluster bootstrap (10,000 draws, seed 20261214), exact
sign tests, model cost and checker confusion intervals (Fig. 6d-i, Supplementary Tables S11-S12).

Inputs: raw_sources/Additional/SD2 and SD4. Outputs to outputs/intermediate/: e2e_boot.csv, e2e_workflows_cost.csv.
"""
import numpy as np, pandas as pd
from scipy.stats import binomtest, beta
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paths import SD, OUT_TAB
w=pd.read_csv(SD/'SD2_workflow_outcomes.csv',encoding='utf-8-sig'); c=pd.read_csv(SD/'SD4_tokens_and_cost_by_phase.csv',encoding='utf-8-sig')
arms=list('ABCDE')
w['ok']=(w.terminal_status=='正确').astype(int); w['wrong']=(w.terminal_status=='错误').astype(int); w['held']=(w.terminal_status=='暂缓').astype(int)
# per-call mean cost by arm-phase
c['cpc']=c.cost_usd/c.calls
def cpc(arm,phase): 
    r=c[(c.scope==arm)&(c.phase==phase)]; return float(r.cpc.iloc[0]) if len(r) else 0.0
shared=c[c.scope=='共享'].cost_usd.sum()/96/4   # per unit per arm (B-E)
def wf_cost(r):
    a=r.arm; cost=r.core_model_calls*cpc(a,'核心执行')
    if a=='B': cost+=r.delegation_calls*cpc('B','单次委派')
    if a in 'CDE':
        cost+=cpc(a,'数据专员委派')+cpc(a,'方法专员委派')
        if a=='E' and r.delegation_calls==3: cost+=cpc('E','风险复核委派')
    if a in 'DE':
        cost+=r.initial_check_calls*cpc(a,'初检')+r.final_gate_calls*cpc(a,'终验')+r.repair_attempts*cpc(a,'反馈修复')
    if a!='A': cost+=shared
    return cost
w['cost']=w.apply(wf_cost,axis=1)
print('allocated totals',w.groupby('arm').cost.sum().round(3).to_dict())
summ=w.groupby('arm').agg(ok=('ok','mean'),wrong=('wrong','mean'),held=('held','mean'),fcalls=('core_model_calls','mean'),calls=('api_calls','mean'),cost=('cost','mean'))
print(summ.round(4))
piv={v:w.pivot(index='paired_unit_id',columns='arm',values=v) for v in ['ok','wrong','held','core_model_calls','cost','api_calls']}
task_of=w.drop_duplicates('paired_unit_id').set_index('paired_unit_id').task_id
tasks=sorted(task_of.unique()); units_by_task={t:task_of.index[task_of==t] for t in tasks}
rng=np.random.default_rng(20261214); B=10000
boot={}
for b in range(B):
    ts=rng.choice(tasks,len(tasks),replace=True); u=np.concatenate([units_by_task[t] for t in ts])
    for v in piv:
        m=piv[v].loc[u].mean()
        for a in arms:
            boot.setdefault((v,a),[]).append(m[a])
        for a in 'BCDE':
            boot.setdefault((v,a+'-A'),[]).append(m[a]-m['A'])
        for a in 'DE':
            boot.setdefault((v,a+'-C'),[]).append(m[a]-m['C'])
rows=[]
for (v,k),arr in boot.items():
    arr=np.array(arr)
    if '-' in k:
        a,bb=k.split('-'); pt=piv[v][a].mean()-piv[v][bb].mean()
    else: pt=piv[v][k].mean()
    rows.append(dict(metric=v,contrast=k,point=pt,lo=np.percentile(arr,2.5),hi=np.percentile(arr,97.5),lo90=np.percentile(arr,5)))
R=pd.DataFrame(rows); R.to_csv(OUT_TAB/'e2e_boot.csv',index=False)
pd.set_option('display.width',200)
print(R[R.metric.isin(['ok','wrong','held'])].round(4).to_string())
print(R[R.metric.isin(['core_model_calls','cost','api_calls'])].round(4).to_string())
# mcnemar
for v in ['ok','wrong','held']:
    for a,bb in [('E','A'),('D','A'),('B','A'),('C','A'),('E','C'),('D','C')]:
        x=piv[v][a]-piv[v][bb]; up=(x>0).sum(); dn=(x<0).sum()
        p=binomtest(int(up),int(up+dn),0.5).pvalue if up+dn>0 else 1
        print(v,a,'vs',bb,'+',up,'-',dn,'p=',round(p,3))
# cost per correct delivery
tot=c.groupby('scope').cost_usd.sum(); 
ok=w.groupby('arm').ok.sum()
for a in arms:
    t=tot.get(a,0)+(0 if a=='A' else c[c.scope=='共享'].cost_usd.sum()/4)
    print(a,'total',round(t,3),'per wf',round(t/96,4),'per correct',round(t/ok[a],4),'rel',round(t/tot['A']-1,4))
def cp(x,n):
    lo=beta.ppf(0.025,x,n-x+1) if x>0 else 0; hi=beta.ppf(0.975,x+1,n-x) if x<n else 1; return round(lo,3),round(hi,3)
ev=pd.read_csv(SD/'SD3_check_repair_events.csv',encoding='utf-8-sig')
for a in ['E','D']:
    g=ev[ev.arm==a]; cc=g.confusion_class.value_counts()
    tp,fn,fp,tn=(int(cc.get(c,0)) for c in ('TP','FN','FP','TN'))
    ra,rs=int(g.repair_attempts.sum()),int(g.repair_successes.sum())
    print(f'{a}: recall {tp}/{tp+fn}',cp(tp,tp+fn),f'false-positive {fp}/{fp+tn}',cp(fp,fp+tn),f'repair {rs}/{ra}',cp(rs,ra) if ra else '')
w.to_csv(OUT_TAB/'e2e_workflows_cost.csv',index=False)
