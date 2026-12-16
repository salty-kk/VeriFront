"""Unresolved scientific direction in the monetary-policy control (Methods: source applicability).

Twelve direction labels are fixed and two labels from one study are unresolved, giving four assignments. Under each,
direction-specific effects are recomputed by study-weighted aggregation (mean within study, then across studies);
the reported range is the minimum and maximum over assignments.
"""
from __future__ import annotations
import itertools
import pandas as pd


def study_weighted(df: pd.DataFrame, direction_col='direction', study_col='study', effect_col='effect') -> dict:
    s = df.groupby([direction_col, study_col])[effect_col].mean().reset_index()
    return s.groupby(direction_col)[effect_col].mean().to_dict()


def assignment_range(df: pd.DataFrame, unresolved_idx: list, labels=('tightening', 'easing')) -> dict:
    results = []
    for combo in itertools.product(labels, repeat=len(unresolved_idx)):
        d = df.copy()
        d.loc[unresolved_idx, 'direction'] = combo
        results.append(dict(assignment=combo, **study_weighted(d)))
    R = pd.DataFrame(results)
    return dict(assignments=R, range={lab: (R[lab].min(), R[lab].max()) for lab in labels if lab in R})
