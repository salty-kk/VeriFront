"""Independently recompute the 12 task-level statistics in Supplementary Data 6.

Covariance conventions include HC0 for the grouped-binomial NT09 model and HAC(12)
for the month-major NT10 series, alongside the other task-specific estimators.
Output: outputs/intermediate/reference_estimates_check.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SD, TASK_DATA, OUT_TAB


def read(name):
    return pd.read_csv(TASK_DATA / name, encoding='utf-8-sig')


def design(df, cols):
    return np.c_[np.ones(len(df)), df[cols].to_numpy(float)]


def ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, y - X @ b


def r2(y, r):
    return 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))


def se_ols(X, r, kind='nonrobust', groups=None, maxlags=None):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    if kind == 'nonrobust':
        V = XtXi * (r @ r) / (n - k)
    elif kind == 'HC3':
        h = np.einsum('ij,jk,ik->i', X, XtXi, X)
        V = XtXi @ (X.T * (r / (1 - h)) ** 2) @ X @ XtXi
    elif kind == 'HAC':
        u = X * r[:, None]
        S = u.T @ u
        for lag in range(1, maxlags + 1):
            G = u[lag:].T @ u[:-lag]
            S += (1 - lag / (maxlags + 1)) * (G + G.T)
        V = XtXi @ S @ XtXi
    elif kind == 'cluster':
        S = np.zeros((k, k))
        for g in np.unique(groups):
            s = (X[groups == g] * r[groups == g, None]).sum(0)
            S += np.outer(s, s)
        G = len(np.unique(groups))
        V = XtXi @ S @ XtXi * G / (G - 1) * (n - 1) / (n - k)
    return np.sqrt(np.diag(V))


def glm(X, y, family, trials=None, tol=1e-12, maxiter=200, cov_type='nonrobust'):
    """IRLS for Poisson/binomial GLMs; supports model-based or binomial HC0 SEs."""
    b = np.zeros(X.shape[1])
    if family == 'poisson':
        b[0] = np.log(y.mean())
    for _ in range(maxiter):
        eta = X @ b
        if family == 'poisson':
            mu = np.exp(eta); W = mu; z = eta + (y - mu) / mu
        else:
            p = 1 / (1 + np.exp(-eta)); mu = trials * p; W = trials * p * (1 - p); z = eta + (y - mu) / W
        b_new = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        done = np.max(np.abs(b_new - b)) < tol
        b = b_new
        if done:
            break
    eta = X @ b
    if family == 'poisson':
        mu = np.exp(eta); W = mu
    else:
        p = 1 / (1 + np.exp(-eta)); mu = trials * p; W = trials * p * (1 - p)
    bread = np.linalg.inv(X.T @ (W[:, None] * X))
    if cov_type == 'nonrobust':
        covariance = bread
    elif cov_type == 'HC0' and family == 'binomial':
        # One score contribution per grouped-binomial row: x_i * (successes_i - trials_i * p_i).
        score = X * (y - mu)[:, None]
        covariance = bread @ (score.T @ score) @ bread
    else:
        raise ValueError(f'Unsupported covariance type {cov_type!r} for {family!r} GLM')
    return b, np.sqrt(np.diag(covariance)), mu


def mcfadden(y, mu):
    p0 = y.mean()
    ll = np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))
    return 1 - ll / (len(y) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0)))


def median_regression(X, y):
    n, k = X.shape
    c = np.r_[np.zeros(k), 0.5 * np.ones(2 * n)]
    res = linprog(c, A_eq=np.c_[X, np.eye(n), -np.eye(n)], b_eq=y,
                  bounds=[(None, None)] * k + [(0, None)] * (2 * n), method='highs')
    return res.x[:k]


def conditional_logit(X, C):
    """X: groups x alternatives x features; C: groups x alternatives choice indicators."""
    def nll(b):
        e = X @ b; m = e.max(1, keepdims=True)
        return -(np.sum(e * C) - (np.log(np.exp(e - m).sum(1)) + m[:, 0]).sum())

    def grad(b):
        e = X @ b; p = np.exp(e - e.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        return -(np.einsum('ij,ijk->k', C, X) - np.einsum('ij,ijk->k', p, X))

    r = minimize(nll, np.zeros(X.shape[2]), jac=grad, method='BFGS', options=dict(gtol=1e-10))
    e = X @ r.x; p = np.exp(e - e.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    xb = np.einsum('ij,ijk->ik', p, X)
    H = np.einsum('ij,ijk,ijl->kl', p, X, X) - np.einsum('ik,il->kl', xb, xb)
    return r.x, np.sqrt(np.diag(np.linalg.inv(H))), -r.fun


# ------------------------------------------------------------------ tasks
def nt01():
    d = read('NT01_randhie.csv'); cols = [c for c in d.columns if c != 'mdvis']
    X, y = design(d, cols), d.mdvis.to_numpy(float)
    b, se, mu = glm(X, y, 'poisson'); i = cols.index('idp') + 1
    pearson = np.sum((y - mu) ** 2 / mu) / (len(y) - X.shape[1])
    dev = 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    return dict(n=len(y), est=b[i], se=se[i], aux=pearson, fit=dev)


def nt02():
    d = read('NT02_fair.csv'); y = (d.affairs > 0).to_numpy(float)
    X = np.c_[design(d, ['yrs_married', 'age', 'children', 'religious', 'educ']),
              pd.get_dummies(d.occupation, drop_first=True).to_numpy(float),
              pd.get_dummies(d.occupation_husb, drop_first=True).to_numpy(float)]
    b, se, mu = glm(X, y, 'binomial', np.ones(len(y)))
    return dict(n=len(y), est=b[1], se=se[1], aux=y.mean(), fit=mcfadden(y, mu))


def nt03():
    d = read('NT03_macrodata.csv').sort_values(['year', 'quarter'])
    g = d.realgdp.pct_change() * 100
    e = d.assign(g=g, g_lag=g.shift(1)).dropna()
    X, y = design(e, ['unemp', 'infl', 'realint', 'g_lag']), e.g.to_numpy()
    b, r = ols(X, y)
    return dict(n=len(y), est=b[1], se=se_ols(X, r, 'HAC', maxlags=4)[1], aux=y.mean(), fit=r2(y, r))


def nt04():
    d = read('NT04_co2.csv'); d['date'] = pd.to_datetime(d.date); e = d.dropna()
    t = ((e.date - e.date.min()).dt.days / 365.25).to_numpy()
    X = np.c_[np.ones(len(e)), t, pd.get_dummies(e.date.dt.month, drop_first=True).to_numpy(float)]
    y = e.co2.to_numpy(); b, r = ols(X, y)
    return dict(n=len(y), est=b[1], se=se_ols(X, r, 'HAC', maxlags=52)[1], aux=float(d.co2.isna().sum()), fit=r2(y, r))


def nt05():
    d = read('NT05_grunfeld.csv')
    X = np.c_[design(d, ['value', 'capital']), pd.get_dummies(d.firm, drop_first=True).to_numpy(float),
              pd.get_dummies(d.year, drop_first=True).to_numpy(float)]
    y = d.invest.to_numpy(); b, r = ols(X, y)
    return dict(n=len(y), est=b[1], se=se_ols(X, r, 'cluster', groups=d.firm.to_numpy())[1],
                aux=float(d.firm.nunique()), fit=r2(y, r))


def nt06():
    d = read('NT06_anes96.csv'); y = d.vote.to_numpy(float)
    X = design(d, ['PID', 'selfLR', 'ClinLR', 'DoleLR', 'age', 'educ', 'income'])
    b, se, mu = glm(X, y, 'binomial', np.ones(len(y)))
    return dict(n=len(y), est=b[1], se=se[1], aux=y.mean(), fit=mcfadden(y, mu))


def nt07():
    d = read('NT07_statecrime.csv')
    X, y = design(d, ['poverty', 'hs_grad', 'single', 'urban']), d.violent.to_numpy()
    b, r = ols(X, y); k = X.shape[1]
    h = np.einsum('ij,jk,ik->i', X, np.linalg.inv(X.T @ X), X)
    cook = r ** 2 / (k * (r @ r) / (len(y) - k)) * h / (1 - h) ** 2
    return dict(n=len(y), est=b[1], se=se_ols(X, r, 'HC3')[1], aux=cook.max(), fit=r2(y, r))


def nt08():
    d = read('NT08_modechoice.csv').sort_values(['individual', 'mode'])
    n_ind, n_alt = d.individual.nunique(), d.groupby('individual').size().iloc[0]
    X = d[['ttme', 'invc', 'invt', 'gc']].to_numpy(float).reshape(n_ind, n_alt, -1)
    b, se, ll = conditional_logit(X, d.choice.to_numpy(float).reshape(n_ind, n_alt))
    return dict(n=len(d), est=b[0], se=se[0], aux=float(n_ind), fit=ll)


def nt09():
    d = read('NT09_star98.csv')
    n = (d.NABOVE + d.NBELOW).to_numpy(float)
    y = d.NABOVE.to_numpy(float)
    # SD6 reference specification: eight main effects; grouped-binomial HC0 covariance.
    cols = ['LOWINC', 'PERASIAN', 'PERBLACK', 'PERHISP', 'PERMINTE', 'AVYRSEXP', 'PTRATIO', 'PCTAF']
    X = design(d, cols)
    b, se, mu = glm(X, y, 'binomial', n, cov_type='HC0')
    i = cols.index('LOWINC') + 1
    dev = 2 * np.sum(np.where(y > 0, y * np.log(y / mu), 0)
                     + np.where(n - y > 0, (n - y) * np.log((n - y) / (n - mu)), 0))
    return dict(n=len(y), est=b[i], se=se[i], aux=n.sum(), fit=dev)

def nt10():
    d = read('NT10_elnino.csv'); months = list(d.columns[1:])
    L = d.melt(id_vars='YEAR', var_name='month', value_name='sst')
    L['m'] = L.month.map({m: i for i, m in enumerate(months)})
    # Preserve the month-major row order used for the SD6 HAC(12) reference estimate.
    L = L.sort_values(['m', 'YEAR'], kind='mergesort').reset_index(drop=True)
    X = np.c_[np.ones(len(L)), L.YEAR.to_numpy(float), pd.get_dummies(L.m, drop_first=True).to_numpy(float)]
    y = L.sst.to_numpy(); b, r = ols(X, y)
    return dict(n=len(y), est=b[1], se=se_ols(X, r, 'HAC', maxlags=12)[1], aux=y.mean(), fit=r2(y, r))


def nt11():
    d = read('NT11_nile.csv').sort_values('year'); v = d.volume.to_numpy()
    sse = {k: ((v[:k] - v[:k].mean()) ** 2).sum() + ((v[k:] - v[k:].mean()) ** 2).sum() for k in range(10, len(v) - 9)}
    k = min(sse, key=sse.get)
    return dict(n=len(v), est=float(d.year.iloc[k]), se=np.nan, aux=v[k:].mean() - v[:k].mean(), fit=sse[k])


def nt12():
    d = read('NT12_engel.csv')
    X, y = np.c_[np.ones(len(d)), np.log(d.income)], np.log(d.foodexp.to_numpy())
    b, r = ols(X, y)
    q = median_regression(design(d, ['income']), d.foodexp.to_numpy())
    return dict(n=len(y), est=b[1], se=se_ols(X, r, 'HC3')[1], aux=q[1], fit=r2(y, r))


TASKS = dict(NT01=nt01, NT02=nt02, NT03=nt03, NT04=nt04, NT05=nt05, NT06=nt06, NT07=nt07, NT08=nt08,
             NT09=nt09, NT10=nt10, NT11=nt11, NT12=nt12)

if __name__ == '__main__':
    ref = pd.read_csv(SD / 'SD6_reference_estimates.csv', encoding='utf-8-sig').set_index('task_id')
    rows = []
    for t, r in ref.iterrows():
        target = dict(n=r['使用样本数'], est=r['主指标值'], se=r['标准误'], aux=r['辅助指标值'], fit=r['拟合指标值'])
        got = TASKS[t]() if t in TASKS else None
        for q, v in target.items():
            g = np.nan if got is None else got[q]
            ok = (np.isnan(v) and np.isnan(g)) or (not np.isnan(g) and np.isclose(g, v, rtol=1e-6, atol=1e-9))
            status = 'not_evaluated' if got is None else ('match' if ok else 'MISMATCH')
            rows.append(dict(task=t, quantity=q, sd6=v, recomputed=g, status=status))
    R = pd.DataFrame(rows)
    R.to_csv(OUT_TAB / 'reference_estimates_check.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 160)
    print(R.to_string(index=False))
    print('\nSummary:', R.groupby('status').size().to_dict())
