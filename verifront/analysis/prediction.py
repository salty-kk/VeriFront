"""Held-out prediction of substitution effects from arm-level binomial counts (Methods: binomial models; decision-time
model and simple baselines; outer holdouts and complete-refit resampling).

Variants: stage, additive (+F1,F3-F6), interaction (+ proxy x substitute), pooling (+ task and state intercepts with
penalty precision 4, unstandardized indicators), decision-time (arm + position), plus zero and substitute-mean
comparators (the complete-refit bootstrap is 绘图与分析脚本/analysis/predboot.py). Fixed effects are standardized on the training fold; penalty precision 1 (intercept 1e-6);
L-BFGS-B, maxiter 600, ftol 1e-11, gtol 1e-6.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize

P = ['F1', 'F3', 'F4', 'F5', 'F6']
ARM_MAP = {'control:gpt-5.5-2026-04-23': 'F', 'deepseek-v3.2': 'DS', 'gpt-5.4-mini-2026-03-17': 'Mini'}


def prepare(A: pd.DataFrame) -> pd.DataFrame:
    A = A.copy()
    if 'armc' not in A:
        A['armc'] = A.arm.map(ARM_MAP)
    A['pos'] = A.step_no / 12
    return A


def design(df: pd.DataFrame, spec: str, step_types) -> pd.DataFrame:
    X = {f'arm={c}': (df.armc == c).astype(float) for c in ('F', 'DS', 'Mini')}
    if spec in ('stage', 'additive', 'interaction', 'pooling'):
        X.update({f'type={t}': (df.step_type == t).astype(float) for t in step_types})
    X['pos'] = df.pos.astype(float)
    if spec in ('stage', 'additive', 'interaction', 'pooling'):
        X['F2'] = df.F2.astype(float)
    if spec in ('additive', 'interaction', 'pooling'):
        X.update({p: df[p].astype(float) for p in P})
    if spec in ('interaction', 'pooling'):
        X.update({f'{m}*{p}': (df.armc == m) * df[p].astype(float) for m in ('Mini', 'DS') for p in P})
    return pd.DataFrame(X, index=df.index)


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, spec: str, step_types) -> pd.Series:
    Xtr, Xte = design(tr, spec, step_types), design(te, spec, step_types)
    keep = Xtr.columns[Xtr.std() > 0]
    Xtr, Xte = Xtr[keep], Xte[keep]
    mu, sd = Xtr.mean(), Xtr.std(ddof=0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    lam = [1e-6] + [1.0] * Xtr.shape[1]
    if spec == 'pooling':
        def groups(d):
            return pd.concat([pd.get_dummies('t=' + d.task.astype(str)), pd.get_dummies('s=' + d.key)], axis=1).astype(float)
        Gtr = groups(tr)
        Gte = groups(te).reindex(columns=Gtr.columns, fill_value=0.0)   # unseen task/state intercepts are zero
        Xtr, Xte = pd.concat([Xtr, Gtr], axis=1), pd.concat([Xte, Gte], axis=1)
        lam += [4.0] * Gtr.shape[1]
    lam = np.array(lam)
    X = np.c_[np.ones(len(Xtr)), Xtr.to_numpy(float)]
    n, k = tr.n.to_numpy(float), tr.k.to_numpy(float)
    f = lambda b: np.sum(n * np.logaddexp(0, X @ b) - k * (X @ b)) + 0.5 * np.sum(lam * b * b)
    g = lambda b: X.T @ (n / (1 + np.exp(-(X @ b))) - k) + lam * b
    r = minimize(f, np.zeros(X.shape[1]), jac=g, method='L-BFGS-B', options=dict(maxiter=600, ftol=1e-11, gtol=1e-6))
    Xt = np.c_[np.ones(len(Xte)), Xte.to_numpy(float)]
    return pd.Series(1 / (1 + np.exp(-(Xt @ r.x))), index=te.index)


def contrasts(df: pd.DataFrame, phat: pd.Series) -> pd.DataFrame:
    out = []
    for key, g in df.groupby('key'):
        pf = phat[g.index[g.armc == 'F'][0]]
        for m in ('Mini', 'DS'):
            out.append((g.task.iloc[0], key, m, phat[g.index[g.armc == m][0]] - pf))
    return pd.DataFrame(out, columns=['task', 'key', 'model', 'val'])


def observed(df):
    return contrasts(df, df.k / df.n)


def tb_rmse(pred, obs):
    m = pred.merge(obs, on=['task', 'key', 'model'], suffixes=('_p', '_o'))
    return float(np.sqrt(((m.val_p - m.val_o) ** 2).groupby(m.task).mean().mean()))


def holdout_predictions(A: pd.DataFrame, spec: str, by: str = 'task') -> pd.DataFrame:
    step_types = sorted(A.step_type.unique())
    groups = A.task if by == 'task' else A.repository
    if spec in ('zero', 'armmean'):
        obs = observed(A); og = obs.task.map(dict(zip(A.task, groups))); out = []
        for gv in og.unique():
            te = obs[og == gv].copy()
            if spec == 'zero':
                te['val'] = 0.0
            else:
                tr = obs[og != gv]
                te['val'] = te.model.map(tr.groupby(['model', 'task']).val.mean().groupby('model').mean())
            out.append(te)
        return pd.concat(out)
    return pd.concat([contrasts(A[groups == gv], fit_predict(A[groups != gv], A[groups == gv], spec.replace('decision', 'pos'), step_types))
                      for gv in groups.unique()])


SPECS = ['stage', 'additive', 'interaction', 'pooling', 'decision', 'zero', 'armmean']


def rmse_table(A: pd.DataFrame) -> pd.DataFrame:
    A = prepare(A); obs = observed(A)
    return pd.DataFrame([dict(model=s, holdout=by, rmse=tb_rmse(holdout_predictions(A, s, by), obs))
                         for s in SPECS for by in ('task', 'repository')])

