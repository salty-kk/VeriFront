"""Check the re-implemented analyses against the submitted Source Data and Supplementary Data.

  * held-out RMSE of all seven predictors (Fig. 3b, Supplementary Fig. S4a / Table S4)
  * retrospective allocation success of fixed rules and quality routers (Fig. 6a, Supplementary Fig. S7a)
  * reference estimates of the held-out tasks (Supplementary Data 6)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from verifront.analysis.prediction import rmse_table
from verifront.analysis.allocation import summarize
from verifront.e2e.reference import TASKS
from verifront.config import ARM_COUNTS, SOURCE_DATA, ADDITIONAL_DATA

A = pd.read_csv(ARM_COUNTS)
src = lambda f: pd.read_csv(SOURCE_DATA / f, encoding='utf-8-sig')
fails = 0

# --- prediction RMSE
F3 = src('Fig3.csv').query("panel == 'b'"); S4 = src('FigS4.csv').query("panel == 'a'")
name3 = {'stage': 'Stage', 'additive': '+ proxies', 'interaction': '+ interaction', 'pooling': 'Partial pooling'}
name4 = {'decision': 'Decision-time', 'zero': 'Zero effect', 'armmean': 'Substitute mean'}
T = rmse_table(A)
print('Held-out RMSE (pp)')
for r in T.itertuples():
    ser = 'task holdout' if r.holdout == 'task' else 'repository holdout'
    if r.model in name3:
        ref = F3[(F3.label == name3[r.model]) & (F3.series == ser)].value.iloc[0]; ok = abs(100 * r.rmse - ref) < 1e-4
    else:
        ref = S4[(S4.label == name4[r.model]) & (S4.series == ser.replace('holdout', 'held out'))].value.iloc[0]; ok = round(100 * r.rmse, 2) == ref
    fails += not ok
    print(f'  {r.model:12s} {r.holdout:10s} {100 * r.rmse:8.3f}  manuscript {ref:8.3f}  {"match" if ok else "MISMATCH"}')

# --- allocation
S = summarize(A); F6 = src('Fig6.csv').query("panel == 'a'"); S7 = src('FigS7.csv').query("panel == 'a'")
f0 = S.query("policy == 'Frontier'").success.iloc[0]
print('Retrospective allocation, task-balanced success (%)')
for lab in ['Frontier', 'Always Mini', 'Always DeepSeek', 'Static rule']:
    v = 100 * S.query('policy == @lab').success.iloc[0]; ref = F6[F6.label == lab].value.iloc[0]; ok = abs(v - ref) < 1e-6
    fails += not ok; print(f'  {lab:28s} {v:8.3f}  manuscript {ref:8.3f}  {"match" if ok else "MISMATCH"}')
for spec, lab in [('stage', 'Stage'), ('additive', 'Additive'), ('interaction', 'Interaction')]:
    for tau in (0, 0.05, 0.1, 0.2):
        v = 100 * (S.query('policy == @spec and threshold == @tau').success.iloc[0] - f0)
        ref = S7[(S7.label == lab) & (S7.series == f'allowed loss {tau:g}')].value.iloc[0]; ok = abs(v - ref) < 1e-6
        fails += not ok; print(f'  {lab + " router, loss " + format(tau, "g"):28s} {v:+8.3f}  manuscript {ref:+8.3f} (pp vs frontier)  {"match" if ok else "MISMATCH"}')

# --- reference estimates
sd6 = pd.read_csv(ADDITIONAL_DATA / 'SD6_reference_estimates.csv', encoding='utf-8-sig').set_index('task_id')
print('Reference estimates vs Supplementary Data 6')
for t, fn in TASKS.items():
    r = fn(); want = [sd6.loc[t, c] for c in ('使用样本数', '主指标值', '标准误', '辅助指标值', '拟合指标值')]
    got = [r[k] for k in ('n', 'est', 'se', 'aux', 'fit')]
    ok = all((np.isnan(w) and np.isnan(g)) or np.isclose(g, w, rtol=1e-6, atol=1e-9) for g, w in zip(got, want))
    fails += not ok
    print(f'  {t}  {"match" if ok else "differs"}')
print('\nall checks passed' if not fails else f'\n{fails} comparisons differ from the supplied reference data'); sys.exit(1 if fails else 0)
