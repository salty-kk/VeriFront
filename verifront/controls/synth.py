"""Numerical reuse for fixed synthetic-control estimators under donor-set changes (Methods: synthetic-control computations).

Weights solve  min_w (x1 - X0 w)' V (x1 - X0 w)  s.t. w >= 0, sum w = 1, with V fixed. Strategies:
  complete     - solve from scratch for every donor set
  exact_cache  - reuse a solution when the identical donor set was solved before
  active_set   - warm-start from the parent's support, verify optimality by KKT, fall back to a full solve
  certificate  - reuse the parent weights unchanged when a KKT certificate shows they remain optimal
                 (removed donors had zero weight; added donors have nonnegative reduced gradient)
Every strategy returns weights and annual paths; `solver_calls` counts refits including parent fits.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def solve(x1, X0, V, w0=None):
    J = X0.shape[1]
    H = X0.T @ V @ X0
    c = X0.T @ V @ x1
    f = lambda w: w @ H @ w - 2 * c @ w
    g = lambda w: 2 * (H @ w - c)
    w0 = np.full(J, 1 / J) if w0 is None else w0
    r = minimize(f, w0, jac=g, method='SLSQP', bounds=[(0, 1)] * J,
                 constraints=[dict(type='eq', fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(J))],
                 options=dict(ftol=1e-14, maxiter=1000))
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def kkt_ok(x1, X0, V, w, tol=1e-7):
    g = 2 * (X0.T @ V @ (X0 @ w - x1))
    act = w > 1e-9
    if not act.any():
        return False
    lam = g[act].mean()
    return bool(np.all(np.abs(g[act] - lam) <= tol * max(1, abs(lam))) and np.all(g[~act] >= lam - tol * max(1, abs(lam))))


class Reuser:
    def __init__(self, x1, X0_full, V, Y0_full):
        self.x1, self.X0, self.V, self.Y0 = x1, X0_full, V, Y0_full
        self.cache, self.solver_calls, self.parent = {}, 0, None

    def _full(self, donors):
        self.solver_calls += 1
        return solve(self.x1, self.X0[:, donors], self.V)

    def fit_parent(self, donors):
        w = self._full(donors)
        self.parent = (tuple(donors), w)
        self.cache[tuple(donors)] = w
        return w

    def weights(self, donors, strategy):
        donors = list(donors)
        if strategy == 'complete':
            return self._full(donors)
        if strategy == 'exact_cache':
            key = tuple(donors)
            if key not in self.cache:
                self.cache[key] = self._full(donors)
            return self.cache[key]
        pd_, pw = self.parent
        pmap = dict(zip(pd_, pw))
        w0 = np.array([pmap.get(j, 0.0) for j in donors])
        if strategy == 'certificate':
            removed_positive = any(pmap[j] > 1e-9 for j in pd_ if j not in donors)
            if not removed_positive and w0.sum() > 0 and kkt_ok(self.x1, self.X0[:, donors], self.V, w0 / w0.sum()):
                return w0 / w0.sum()
            return self._full(donors)
        if strategy == 'active_set':
            sup = [i for i, j in enumerate(donors) if pmap.get(j, 0) > 1e-9]
            if sup:
                self.solver_calls += 1
                ws = solve(self.x1, self.X0[:, [donors[i] for i in sup]], self.V)
                w = np.zeros(len(donors)); w[sup] = ws
                if kkt_ok(self.x1, self.X0[:, donors], self.V, w):
                    return w
            return self._full(donors)
        raise ValueError(strategy)

    def path(self, donors, w):
        return self.Y0[:, donors] @ w
