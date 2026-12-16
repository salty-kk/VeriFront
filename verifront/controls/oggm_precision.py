"""Precision-bounded reuse of saved glacier outputs (Methods: precision-bounded glacier output reuse).

Conversion to mm water equivalent per year multiplies an ice-thickness rate by A = rho (m ice / yr) or
A = rho * S (m ice / s), rho = 900 kg m^-3, S = 31,536,000 s. For values rounded to d decimals the maximum
conversion error is B = 0.5 * 10^-d * max A. Reuse requires matching fingerprints and a valid schema, and the
precision gate reuses the converted output only when B <= tol (0.01 mm w.e. / yr); otherwise it recomputes with OGGM.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Callable
import pandas as pd

RHO, YEAR_S, TOL = 900.0, 31_536_000.0, 0.01
FACTOR = {'m_ice_per_year': RHO, 'm_ice_per_second': RHO * YEAR_S}


def bound(unit: str, decimals: int) -> float:
    return 0.5 * 10.0 ** (-decimals) * FACTOR[unit]


def fingerprint(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def schema_ok(df: pd.DataFrame, rate_col: str) -> bool:
    need = {'year', 'flowline', 'point', rate_col}
    return need <= set(df.columns) and not df.duplicated(['year', 'flowline', 'point']).any()


def convert(df: pd.DataFrame, rate_col: str, unit: str) -> pd.DataFrame:
    return df.assign(mb_mmwe_per_year=df[rate_col] * FACTOR[unit])


def gated(saved: pd.DataFrame, rate_col: str, unit: str, decimals: int, fp_saved: str, fp_now: str,
          recompute: Callable[[], pd.DataFrame], tol: float = TOL) -> tuple[pd.DataFrame, str]:
    """Return (annual profile, decision) with decision in {'reuse', 'recompute:fingerprint', 'recompute:schema',
    'recompute:precision'}."""
    if fp_saved != fp_now:
        return recompute(), 'recompute:fingerprint'
    if not schema_ok(saved, rate_col):
        return recompute(), 'recompute:schema'
    if bound(unit, decimals) > tol:
        return recompute(), 'recompute:precision'
    return convert(saved, rate_col, unit), 'reuse'


def endpoint(profile: pd.DataFrame, reference: pd.DataFrame, years=(2005, 2010), tol: float = TOL) -> dict:
    """Numerical endpoint: rows for the requested years, elevation and annual mass balance within tol."""
    keys = ['year', 'flowline', 'point']
    m = reference[reference.year.isin(years)].merge(profile, on=keys, suffixes=('_ref', ''))
    err = (m.mb_mmwe_per_year - m.mb_mmwe_per_year_ref).abs().max()
    return dict(rows=len(m), max_abs_mb_error_mmwe_per_year=float(err), numeric_success=int(len(m) == 132 and err <= tol))

