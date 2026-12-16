"""Class-size IV specifications from the Maimonides example (Methods; Supplementary Methods: class-size control).

Two-stage least squares with the rule-based instrument e/(floor((e-1)/40)+1), school-clustered covariance with
multiplier [G/(G-1)][(n-1)/(n-k)] and t_{G-1} confidence limits.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """final5.dta inclusion rules and transformations."""
    d = raw.copy()
    for s, n in (('avgverb', 'numverb'), ('avgmath', 'nummath')):
        d.loc[d[s] > 100, s] -= 100
        d.loc[d[n] <= 0, s] = np.nan
    d = d[(d.classize > 1) & (d.classize < 45) & (d.c_size > 5) & (d.c_leom == 1) & (d.c_pik < 3)]
    d = d[d.avgverb.notna()]
    e = d.c_size
    d['func1'] = e / (np.floor((e - 1) / 40) + 1)
    d['c_size2'] = e ** 2 / 100
    d['trend'] = np.select([e <= 40, e <= 80, e <= 120, e <= 160], [e, 20 + e / 2, 100 / 3 + e / 3, 130 / 3 + e / 4], np.nan)
    return d


SPECS = {
    'linear': ['c_size', 'tipuach'],
    'quadratic': ['c_size', 'c_size2', 'tipuach'],
    'piecewise': ['trend', 'tipuach'],
    'piecewise_no_ses': ['trend'],
}


def tsls_clustered(d: pd.DataFrame, y: str, controls: list, endog='classize', instr='func1', cluster='schlcode',
                   level=0.95) -> dict:
    d = d.dropna(subset=[y, endog, instr, cluster] + controls)
    n = len(d)
    W = np.c_[np.ones(n), d[controls].to_numpy(float)]
    X = np.c_[d[endog].to_numpy(float), W]
    Z = np.c_[d[instr].to_numpy(float), W]
    Y = d[y].to_numpy(float)
    Pz = Z @ np.linalg.solve(Z.T @ Z, Z.T)
    Xh = Pz @ X
    XhXi = np.linalg.inv(Xh.T @ X)
    b = XhXi @ (Xh.T @ Y)
    u = Y - X @ b
    k = X.shape[1]
    g = d[cluster].to_numpy()
    S = np.zeros((k, k))
    for c in np.unique(g):
        s = (Xh[g == c] * u[g == c, None]).sum(0)
        S += np.outer(s, s)
    G = len(np.unique(g))
    V = XhXi @ S @ XhXi.T * (G / (G - 1)) * ((n - 1) / (n - k))
    se = float(np.sqrt(V[0, 0]))
    t = stats.t.ppf(0.5 + level / 2, G - 1)
    return dict(estimate=float(b[0]), clustered_se=se, lower=float(b[0] - t * se), upper=float(b[0] + t * se),
                sample_size=n, schools=G)
