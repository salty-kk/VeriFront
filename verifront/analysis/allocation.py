"""Retrospective allocation rules (Methods: quality predictors and retrospective allocation rules; resource prediction
and matched-allocation comparison; calls, tokens and the cost of continuation).

Quality: task-held-out ridge regressions (penalty 1, unpenalized intercept, predictors standardized on training
tasks) of the empirical contrasts, clipped to [-1, 1]. Quality router: m* = argmax_m prediction, chosen when its
prediction >= -tau, else the frontier. Joint router: among substitutes with prediction >= -tau and predicted saving
> 0, the one with the largest predicted saving (ties by the fixed order Mini, DS). Policy value at a state is the
empirical success of the selected arm, averaged within and then across tasks.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .prediction import prepare, P

THRESHOLDS = (0.0, 0.05, 0.10, 0.20)
ORDER = ('Mini', 'DS')


def contrast_table(A: pd.DataFrame) -> pd.DataFrame:
    A = prepare(A)
    st = A.drop_duplicates('key').set_index('key')
    p = (A.k / A.n).groupby([A.key, A.armc]).first().unstack()
    rows = []
    for key in st.index:
        for m in ORDER:
            rows.append(dict(key=key, task=st.loc[key, 'task'], model=m, delta=p.loc[key, m] - p.loc[key, 'F'],
                             step_type=st.loc[key, 'step_type'], pos=st.loc[key, 'pos'], **{f: st.loc[key, f] for f in ['F2'] + P}))
    return pd.DataFrame(rows), p


def _design(C, spec, types):
    X = {'sub=DS': (C.model == 'DS').astype(float), 'sub=Mini': (C.model == 'Mini').astype(float)}
    X.update({f'type={t}': (C.step_type == t).astype(float) for t in types})
    X['pos'] = C.pos.astype(float); X['F2'] = C.F2.astype(float)
    if spec in ('additive', 'interaction'):
        X.update({p: C[p].astype(float) for p in P})
    if spec == 'interaction':
        X.update({f'{m}*{p}': (C.model == m) * C[p].astype(float) for m in ORDER for p in P})
    return pd.DataFrame(X, index=C.index)


def ridge_fit_predict(tr, te, y, spec, types, alpha=1.0):
    Xtr, Xte = _design(tr, spec, types), _design(te, spec, types)
    keep = Xtr.columns[Xtr.std(ddof=0) > 0]
    mu, sd = Xtr[keep].mean(), Xtr[keep].std(ddof=0)
    Ztr, Zte = ((Xtr[keep] - mu) / sd).to_numpy(), ((Xte[keep] - mu) / sd).to_numpy()
    yt = tr[y].to_numpy(float); ym = yt.mean()
    b = np.linalg.solve(Ztr.T @ Ztr + alpha * np.eye(Ztr.shape[1]), Ztr.T @ (yt - ym))
    return pd.Series(ym + Zte @ b, index=te.index)


def heldout_quality(C, spec):
    types = sorted(C.step_type.unique()); out = []
    for t in C.task.unique():
        tr, te = C[C.task != t], C[C.task == t]
        out.append(ridge_fit_predict(tr, te, 'delta', spec, types).clip(-1, 1))
    return pd.concat(out).reindex(C.index)


def quality_router(C, pred, tau):
    sel = {}
    for key, g in C.assign(pred=pred).groupby('key'):
        best = g.sort_values('pred', ascending=False, kind='stable').iloc[0]
        sel[key] = best.model if best.pred >= -tau else 'F'
    return sel


def arm_prior_router(C, tau):
    sel = {}
    for t in C.task.unique():
        tr = C[C.task != t]
        prior = tr.groupby(['model', 'task']).delta.mean().groupby('model').mean()
        m = max(ORDER, key=lambda x: prior[x])
        for key in C[C.task == t].key.unique():
            sel[key] = m if prior[m] >= -tau else 'F'
    return sel


def joint_router(C, qpred, spred, tau):
    sel = {}
    for key, g in C.assign(q=qpred, s=spred).groupby('key'):
        e = g[(g.q >= -tau) & (g.s > 0)]
        if e.empty:
            sel[key] = 'F'
        else:
            e = e.assign(o=e.model.map({m: i for i, m in enumerate(ORDER)})).sort_values(['s', 'o'], ascending=[False, True])
            sel[key] = e.iloc[0].model
    return sel


def static_rule(C):
    st = C.drop_duplicates('key')
    return {k: ('Mini' if f2 < 2 else 'F') for k, f2 in zip(st.key, st.F2)}


def fixed(C, arm):
    return {k: arm for k in C.key.unique()}


def policy_value(C, p, sel):
    st = C.drop_duplicates('key')[['key', 'task']]
    v = st.assign(val=[p.loc[k, sel[k]] for k in st.key])
    return float(v.groupby('task').val.mean().mean())


def matched_random_value(C, p, sel):
    st = C.drop_duplicates('key')[['key', 'task']].assign(arm=lambda d: d.key.map(sel))
    vals = []
    for t, g in st.groupby('task'):
        f = g.arm.value_counts(normalize=True)
        vals.append(np.mean([sum(f.get(a, 0) * p.loc[k, a] for a in ('F', 'Mini', 'DS')) for k in g.key]))
    return float(np.mean(vals))


def summarize(A, resource_savings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Success of every rule. `resource_savings` (columns key, model, saving) enables the joint router."""
    C, p = contrast_table(A)
    rows = [dict(policy=n, threshold=np.nan, success=policy_value(C, p, s)) for n, s in
            [('Frontier', fixed(C, 'F')), ('Always Mini', fixed(C, 'Mini')), ('Always DeepSeek', fixed(C, 'DS')),
             ('Static rule', static_rule(C))]]
    preds = {spec: heldout_quality(C, spec) for spec in ('stage', 'additive', 'interaction')}
    for spec, pr in preds.items():
        for tau in THRESHOLDS:
            s = quality_router(C, pr, tau)
            rows.append(dict(policy=spec, threshold=tau, success=policy_value(C, p, s),
                             matched_random=matched_random_value(C, p, s),
                             delegated=np.mean([v != 'F' for v in s.values()])))
    for tau in THRESHOLDS:
        s = arm_prior_router(C, tau)
        rows.append(dict(policy='arm prior', threshold=tau, success=policy_value(C, p, s)))
    if resource_savings is not None:
        Cs = C.merge(resource_savings, on=['key', 'model'], how='left')
        Cs['saving_per_cap'] = Cs.saving / 12
        types = sorted(C.step_type.unique())
        sp = pd.concat([ridge_fit_predict(Cs[Cs.task != t], Cs[Cs.task == t], 'saving_per_cap', 'additive', types) * 12
                        for t in Cs.task.unique()]).reindex(C.index)
        for tau in THRESHOLDS:
            s = joint_router(C, preds['additive'], sp, tau)
            rows.append(dict(policy='joint', threshold=tau, success=policy_value(C, p, s)))
    return pd.DataFrame(rows)


def call_accounting(C_F: float, C_pi: float, d_pi: float) -> dict:
    s = C_F - C_pi; c = C_pi - C_F + d_pi
    return dict(net_saved=s, continuation=c, absorbed=(c / d_pi if d_pi > 0 else np.nan), reduction=s / C_F)
