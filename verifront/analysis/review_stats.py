"""Recovery accounting for the paired-review panel (Methods: success retention, terminal recovery and diagnostic gap
closure). Input: one row per (task, generator, condition) with initial_status and Y."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd


def decomposition(R: pd.DataFrame) -> pd.DataFrame:
    """q_g, r_gc, u_gc and p_gc = q r + (1 - q) u for each generator and condition."""
    out = []
    for (g, c), d in R.groupby(['generator', 'condition']):
        z = d.initial_status == 'correct'
        out.append(dict(generator=g, condition=c, q=z.mean(), retention=d.Y[z].mean() if z.any() else np.nan,
                        recovery=d.Y[~z].mean() if (~z).any() else np.nan, p=d.Y.mean(),
                        harmful=int(((d.Y == 0) & z).sum()), recovered=int(((d.Y == 1) & ~z).sum())))
    return pd.DataFrame(out)


def gamma_by_task(R: pd.DataFrame, sub='Mini', front='F') -> pd.Series:
    """Gamma = (p_SD - p_FD) - (p_SO - p_FO) within each complete task pair."""
    w = R.pivot_table(index='task', columns=['generator', 'condition'], values='Y')
    need = [(sub, 'diagnostic'), (front, 'diagnostic'), (sub, 'ordinary'), (front, 'ordinary')]
    w = w.dropna(subset=need)
    return (w[need[0]] - w[need[1]]) - (w[need[2]] - w[need[3]])


def gamma_bootstrap(R, B=4000, seed=20261125):
    g = gamma_by_task(R)
    rng = np.random.default_rng(seed)
    draws = np.array([g.to_numpy()[rng.integers(0, len(g), len(g))].mean() for _ in range(B)])
    return dict(gamma=float(g.mean()), lower=float(np.percentile(draws, 2.5)), upper=float(np.percentile(draws, 97.5)),
                tasks=len(g))


def finite_bounds(R: pd.DataFrame, tasks, sub='Mini', front='F') -> tuple[float, float]:
    """Set every unobserved review outcome to 0 or 1 and keep the most extreme Gamma over the full panel."""
    cells = [(t, g, c) for t in tasks for g in (sub, front) for c in ('ordinary', 'diagnostic')]
    obs = {(r.task, r.generator, r.condition): r.Y for r in R.itertuples()}
    missing = [x for x in cells if x not in obs]
    vals = []
    for fill in itertools.product((0, 1), repeat=len(missing)):
        full = dict(obs); full.update(dict(zip(missing, fill)))
        D = pd.DataFrame([dict(task=t, generator=g, condition=c, Y=full[(t, g, c)]) for t, g, c in cells])
        vals.append(gamma_by_task(D, sub, front).mean())
    return float(min(vals)), float(max(vals))
