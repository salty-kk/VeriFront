"""Task-specific evaluator: a delivered artifact is correct when it reproduces the reference sample size, primary
quantity, standard error, auxiliary quantity and fit statistic within tolerance (Methods: prospective experiment)."""
from __future__ import annotations
import json, math
from pathlib import Path
from .reference import reference
from .tasks import RESULT, SCHEMA

TOL = dict(n=0.0, primary=1e-3, se=1e-2, aux=1e-3, fit=1e-3)    # relative tolerances


def read_artifact(workspace: Path) -> dict | None:
    p = Path(workspace) / RESULT
    try:
        a = json.loads(p.read_text(encoding='utf-8'))
        return a if isinstance(a, dict) else None
    except Exception:
        return None


def structural_ok(a: dict | None) -> bool:
    if a is None or not set(SCHEMA) <= set(a):
        return False
    for k in SCHEMA:
        v = a[k]
        if v is None and k == 'se':
            continue
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    return a['n'] > 0


def evaluate(task_id: str, a: dict | None) -> tuple[bool, dict]:
    if not structural_ok(a):
        return False, {'reason': 'missing or malformed artifact'}
    ref = reference(task_id)
    got = dict(n=a['n'], primary=a['primary'], se=a['se'], aux=a['aux'], fit=a['fit'])
    want = dict(n=ref['n'], primary=ref['est'], se=ref['se'], aux=ref['aux'], fit=ref['fit'])
    detail = {}
    for k, w in want.items():
        g = got[k]
        if w is None or (isinstance(w, float) and math.isnan(w)):
            detail[k] = True
            continue
        detail[k] = bool(g is not None and abs(g - w) <= TOL[k] * max(1.0, abs(w)))
    return all(detail.values()), detail
