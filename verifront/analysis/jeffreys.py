"""Finite-repeat label sensitivity: task-level substitution effects under independent Jeffreys distributions for every
physical arm, with one frontier draw per state shared by both contrasts (Methods: equation for the Jeffreys
distribution; Fig. 2e uses 4,000 draws with seed 20261125)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .prediction import prepare


def task_effects(A: pd.DataFrame, draws=4000, seed=20261125, order=('F', 'Mini', 'DS')) -> pd.DataFrame:
    A = prepare(A)
    W = A.pivot_table(index=['task', 'key'], columns='armc', values=['n', 'k']).sort_index()
    rng = np.random.default_rng(seed)
    P = {a: rng.beta(W['k'][a].to_numpy() + .5, W['n'][a].to_numpy() - W['k'][a].to_numpy() + .5, size=(draws, len(W)))
         for a in order}
    tasks = W.index.get_level_values('task').to_numpy()
    rows = []
    for m in ('Mini', 'DS'):
        D = P[m] - P['F']
        for t in np.unique(tasks):
            v = 100 * D[:, tasks == t].mean(1)
            rows.append(dict(task=t, model=m, median=np.median(v), lower=np.percentile(v, 2.5), upper=np.percentile(v, 97.5),
                             states=int((tasks == t).sum())))
    return pd.DataFrame(rows)
