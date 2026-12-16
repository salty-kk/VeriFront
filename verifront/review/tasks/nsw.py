"""National Supported Work review task (Methods: NSW repairs; equations for the randomized benchmark and the
treated-target observational contrast).

Data: Dehejia-Wahba NSW files (185 treated, 260 randomized controls), PSID controls (2,490) and CPS controls
(15,992), columns treat, age, educ, black, hisp, married, nodegree, re74, re75, re78.
Plan fields: strata_earnings ('pre' uses re74/re75, 'post' uses re78), benchmark_population ('full' | 'overlap').
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ...checks import Check


def strata(df: pd.DataFrame, earnings: str) -> pd.Series:
    e1, e2 = ('re74', 're75') if earnings == 'pre' else ('re78', 're78')
    return ((df.age >= 25).astype(int).astype(str) + (df.nodegree == 1).astype(int).astype(str)
            + (df[e1] > 1000).astype(int).astype(str) + (df[e2] > 1000).astype(int).astype(str))


def rct_benchmark(T: pd.DataFrame, E: pd.DataFrame) -> tuple[float, float]:
    tau = T.re78.mean() - E.re78.mean()
    se = np.sqrt(T.re78.var(ddof=1) / len(T) + E.re78.var(ddof=1) / len(E))
    return float(tau), float(se)


def observational(T: pd.DataFrame, X: pd.DataFrame, cT: pd.Series, cX: pd.Series) -> float:
    shared = sorted(set(cT) & set(cX))
    nT = cT.value_counts()
    w = {c: nT[c] / sum(nT[u] for u in shared) for c in shared}
    return float(sum(w[c] * (T.re78[cT == c].mean() - X.re78[cX == c].mean()) for c in shared))


class NSW:
    name = 'nsw'
    output_cap = 896
    placebo_note = 'Earnings are recorded in 1982 US dollars; the executor reports values to two decimal places.'

    def __init__(self, nsw: pd.DataFrame, psid: pd.DataFrame, cps: pd.DataFrame, tol=1e-6):
        self.T, self.E = nsw[nsw.treat == 1], nsw[nsw.treat == 0]
        self.out = {'PSID': psid, 'CPS': cps}
        self.tol = tol

    def task_prompt(self):
        return ("Using the NSW experiment (treated and randomized controls) and the PSID and CPS comparison samples, "
                "report the randomized earnings benchmark for 1978 and observational treated-target comparisons on a "
                "shared support of strata defined by age>=25, no diploma, and earnings above 1,000 in two years. "
                "Return a JSON plan with fields strata_earnings ('pre' or 'post') and benchmark_population "
                "('full' or 'overlap').")

    def execute(self, plan):
        se = plan.get('strata_earnings'); bp = plan.get('benchmark_population')
        if se not in ('pre', 'post') or bp not in ('full', 'overlap'):
            return None
        cT = strata(self.T, se)
        res = {}
        if bp == 'full':
            res['rct'], res['rct_se'] = rct_benchmark(self.T, self.E)
        else:
            cE = strata(self.E, se)
            common = set(cT) & set.intersection(*[set(strata(X, se)) for X in self.out.values()])
            res['rct'], res['rct_se'] = rct_benchmark(self.T[cT.isin(common)], self.E[cE.isin(common)])
        for name, X in self.out.items():
            res[name] = observational(self.T, X, cT, strata(X, se))
        return res

    def reference(self):
        return self.execute({'strata_earnings': 'pre', 'benchmark_population': 'full'})

    def score(self, art):
        if not art:
            return 'no_artifact'
        ref = self.reference()
        return 'correct' if all(abs(art.get(k, np.nan) - v) <= self.tol for k, v in ref.items()) else 'science_error'

    def checks(self):
        return [Check('pretreatment_strata', lambda p: p.get('strata_earnings') == 'pre', {'strata_earnings': 'pre'}),
                Check('full_randomized_benchmark', lambda p: p.get('benchmark_population') == 'full',
                      {'benchmark_population': 'full'})]

    def findings(self, plan, art):
        f = []
        if plan.get('strata_earnings') != 'pre':
            f.append('The strata use 1978 earnings, which are the outcome and are affected by treatment; stratification '
                     'must use pre-treatment earnings (1974 and 1975).')
        if plan.get('benchmark_population') != 'full':
            f.append('The randomized benchmark is restricted to the observational overlap; the experimental benchmark '
                     'must use the full randomized population.')
        return f
